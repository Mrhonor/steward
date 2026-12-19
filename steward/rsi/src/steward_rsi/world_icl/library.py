"""Versioned workflow cards, semantic matching and bounded prompt rendering."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
from typing import Any

from .schema import (
    VALID_STATUSES,
    WICL_METHOD,
    approx_tokens,
    scope_tokens,
    wicl_version_tag,
    word_bag,
)

LIBRARY_FORMAT = "steward-wicl-library-v1"
CARD_ID_PREFIX = "wicl-"
VALID_ACTION_FAMILIES = (
    "observe", "navigate", "pick", "place", "open", "close",
    "press", "push", "handover", "mate", "verify", "slow_path",
)
VALID_ARM_POLICIES = (
    "closer_free_arm", "empty_gripper", "opposite_free_arm",
    "dual_coordinated", "active_holding_arm", "any_free_arm",
)
VALID_EMBODIMENT_TAGS = ("mobile", "bimanual", "humanoid", "tabletop")
VALID_RELATION_OPERATORS = (
    "between",
    "beside",
    "inside",
    "on_top_of",
    "open_first",
    "close_after",
    "open_enclosure",
    "close_enclosure",
    "multi_object",
    "vertical_rank",
    "compartment_region",
    "turn_on",
    "turn_off",
    "stack",
    "put_both",
    "drawer",
    "cabinet",
    "microwave",
    "stove",
)
CARD_ID_RE = re.compile(r"^(?:wicl|mem)-[0-9a-f]{12}$")

# Strictly general action verb, object-role & relation-operator vocabularies (zero benchmark/task IDs).
_VERB_SYNONYMS: dict[str, tuple[str, ...]] = {
    "pick": (
        "pick", "picking", "pnp", "grasp", "grab", "lift", "take", "retrieve",
        "retrieval", "swap", "select", "put", "place", "set", "move",
    ),
    "place": ("place", "pnp", "put", "set", "move", "drop", "stack", "insert", "insertion", "seat", "swap"),
    "open": ("open", "pull", "slide_open", "unlatch"),
    "close": ("close", "shut", "push_shut"),
    "press": (
        "press", "turn_on", "turn_off", "switch_on", "switch_off",
        "flip_on", "flip_off", "toggle_on", "toggle_off",
        "power_on", "power_off", "toggle", "activate", "deactivate", "switch", "light",
    ),
    "push": ("push", "pushing", "slide", "sliding", "shove", "nudge"),
    "handover": ("transfer", "handover", "hand", "pass"),
    "mate": ("insert", "insertion", "mate", "align", "assemble", "fasten", "screw"),
    "navigate": ("navigate", "approach", "dock"),
    "wipe": ("wipe", "clean", "sweep"),
    "pour": ("pour", "dump", "empty"),
}

_ROLE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "graspable": (
        "cube", "block", "object", "part", "item", "payload", "sample", "tool", "cylinder",
        "vessel", "cup", "mug", "bowl", "apple", "can", "bottle", "pot", "jar", "carton", "book",
    ),
    "container": (
        "bin", "basket", "box", "container", "tray", "rack", "crate", "vessel", "enclosure",
        "receptacle", "organizer",
    ),
    "support_surface": (
        "table", "surface", "platform", "stand", "shelf", "plate", "mat", "board",
        "stove", "counter", "desk", "coaster",
    ),
    "articulated_enclosure": (
        "enclosure", "compartment", "cabinet", "cab", "cupboard", "housing",
        "locker", "microwave", "oven", "fridge", "refrigerator",
    ),
    "hinged_panel": ("door", "hinge", "panel", "lid", "flap", "cover", "gate"),
    "sliding_part": ("drawer", "slider", "slide", "carriage", "rail", "latch"),
    "control_actuator": ("button", "switch", "toggle", "lever", "handle", "knob", "dial", "pad", "panel", "actuator", "valve", "control", "led"),
    "fastener": ("screw", "bolt", "peg", "pin", "hole", "socket"),
}

_PUSH_ACTUATOR_RE = re.compile(
    r"\bpush(?:ing)?\s+(?:down\s+)?(?:the\s+|a\s+|an\s+)?(?:[a-z]+\s+){0,2}"
    r"(?:button|switch|toggle|knob|lever|pad|panel|actuator|dial|key|pedal)\b"
)
_PUSH_SHUT_OR_SLIDE_OPEN_RE = re.compile(r"\b(?:push\s+shut|slide\s+open)\b")
_INTENT_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "it", "its", "this", "that", "these", "those",
    "to", "of", "in", "into", "on", "onto", "at", "by", "for", "from", "with", "as",
    "put", "pick", "up", "place", "set", "move", "take", "grab", "grasp", "lift",
    "retrieve", "bring", "drop", "get", "then", "first", "after", "before", "all",
    "both", "them", "please", "object", "item", "task", "scene", "main",
})

_INSIDE_CONTEXT_RE = re.compile(
    r"\b(?:inside|into)\b|"
    r"\b(?:in|from|out\s+of)\s+(?:the\s+|a\s+|an\s+|top\s+|middle\s+|bottom\s+|upper\s+|lower\s+|"
    r"uppermost\s+|lowermost\s+|topmost\s+|bottommost\s+|left\s+|right\s+|back\s+|front\s+|rear\s+|"
    r"wooden\s+|white\s+|black\s+|open\s+|closed\s+){0,4}"
    r"(?:drawer|drawers|cabinet|cabinets|microwave|oven|basket|bin|box|bowl|pot|tray|container|"
    r"compartment|section|enclosure|fridge|refrigerator|rack|cupboard|locker|organizer)\b"
)
_ON_TOP_CONTEXT_RE = re.compile(
    r"\bon\s+top\s+of\b|\bon_top_of\b|\bonto\b|"
    r"\bon\s+(?:the\s+|a\s+|an\s+)?(?:(?!(?:of|and|or|to|in|into|inside|from|with|then)\b)[a-z]+\s+){0,3}"
    r"(?:plate|dish|saucer|table|stove|burner|cabinet|shelf|counter|desk|tray|mat|board|coaster|"
    r"rack|surface|stand|platform|bowl|box|bin|basket|container|vessel|pot|cup|mug|block|cube|book|carton)\b"
)
_ENCLOSURE_WORDS = frozenset({
    "drawer", "drawers", "cabinet", "cabinets", "cab", "cupboard",
    "microwave", "microwaves", "oven", "ovens", "fridge", "refrigerator",
    "enclosure", "enclosures", "locker", "lockers",
})
_ENCLOSURE_PANEL_WORDS = _ENCLOSURE_WORDS | frozenset({
    "door", "doors", "lid", "lids", "compartment", "compartments",
})
_VERTICAL_RANK_RE = re.compile(
    r"\b(?:top|middle|bottom|upper|lower|uppermost|lowermost|topmost|bottommost)\s+"
    r"(?:[a-z]+\s+){0,2}"
    r"(?:drawer|drawers|shelf|shelves|cabinet|cabinets|compartment|compartments|rack|tier|level|cubby|slot)\b"
)
_COMPARTMENT_REGION_RE = re.compile(
    r"\b(?:back|front|left|right|rear|inner|outer)\s+"
    r"(?:(?:left|right|back|front)\s+)?"
    r"(?:compartment|compartments|section|sections|half|halves|slot|slots|partition|cubby|pocket|bay|chamber|"
    r"side\s+of\s+(?:the\s+)?(?:box|tray|bin|basket|container|drawer|organizer))\b"
)
_MULTI_OBJ_CONJ_RE = re.compile(
    r"\b(?:put|place|pick\s+up|move|set|stack)\s+"
    r"(?:the\s+|a\s+|an\s+)?(?:[a-z]+\s+){1,4}"
    r"and\s+(?:the|a|an)\s+(?:[a-z]+\s+){1,4}"
    r"(?:in|into|inside|on|onto)\b|"
    r"\b(?:in|into|inside|on|onto)\s+"
    r"(?:the\s+|a\s+|an\s+)?(?:[a-z]+\s+){1,6}"
    r"and\s+(?:the|a|an)\s+(?:[a-z]+\s+){1,4}"
    r"(?:in|into|inside|on|onto)\b"
)


def compound_operator_features(ops: set[str] | list[str] | tuple[str, ...]) -> set[str]:
    """Derive high-level compound/spatial-modifier feature tags from relation operators."""
    op_set = {str(op).strip().lower() for op in (ops or ()) if str(op).strip()}
    feats: set[str] = set()
    has_open = bool(op_set & {"open_enclosure", "open_first"})
    has_close = bool(op_set & {"close_enclosure", "close_after"})
    if has_open and has_close:
        feats.add("compound_enclosure")
    if op_set & {"multi_object", "put_both"}:
        feats.add("multi_object")
    if "vertical_rank" in op_set:
        feats.add("vertical_rank")
    if "compartment_region" in op_set:
        feats.add("compartment_region")
    return feats


def operator_workflow_lessons(ops: set[str] | list[str] | tuple[str, ...]) -> list[str]:
    """Return concise, strictly general operational pitfalls for compound/spatial-modifier operators."""
    op_set = {str(op).strip().lower() for op in (ops or ()) if str(op).strip()}
    lessons: list[str] = []
    has_open = bool(op_set & {"open_enclosure", "open_first"})
    has_close = bool(op_set & {"close_enclosure", "close_after"})
    if has_open and "inside" in op_set and has_close:
        lessons.append(
            "Order: open FIRST (verify opened)->pick->place(into=True) INSIDE cavity (never roof/top)->close"
        )
    if op_set & {"multi_object", "put_both"}:
        lessons.append(
            "Sequential: pick+place+verify item 1, re-observe ego_state()/ego_candidates(), then item 2; verify both"
        )
    if "vertical_rank" in op_set:
        if "inside" in op_set and (op_set & {"drawer", "cabinet"}):
            lessons.append(
                "Check spatialContext inside=<drawer/cabinet> & vertical=top/middle/bottom (z); open if closed, never pick open-table peer"
            )
        else:
            lessons.append(
                "Check spatialContext vertical=top/middle/bottom & z order before open so wrong drawer is never pulled"
            )
    if "compartment_region" in op_set:
        lessons.append(
            'Pass alignTo="back"|"front"|"left"|"right" with into=True for target half, not center divider'
        )
    return lessons


def classify_operator_family(
    instruction: str,
    scopes: list[str] | tuple[str, ...] | set[str] = (),
) -> str:
    """Classify an instruction + capability scopes into a general skill/operator family."""
    verbs, _roles, ops = extract_semantic_tokens(instruction)
    has_open = bool(ops & {"open_enclosure", "open_first"}) or ("open" in verbs)
    has_close = bool(ops & {"close_enclosure", "close_after"}) or ("close" in verbs)
    if has_open and has_close and "inside" in ops:
        return "open_enclosure+close"
    if ops & {"multi_object", "put_both"}:
        return "multi_object"
    if "compartment_region" in ops:
        return "compartment_region"
    if "vertical_rank" in ops:
        return "vertical_rank"
    if ops & {"turn_on", "turn_off"}:
        return "control_actuation"
    if "stack" in ops:
        return "stack"
    if "between" in ops:
        return "between"
    if "beside" in ops:
        return "beside"
    if has_open or has_close:
        return "open_enclosure" if has_open else "close_enclosure"
    if "inside" in ops:
        return "inside"
    if "on_top_of" in ops:
        return "on_top_of"
    if "handover" in verbs:
        return "handover"
    if "mate" in verbs:
        return "mate"
    if "press" in verbs:
        return "press"
    if "push" in verbs and not (verbs & {"pick", "place"}):
        return "push"
    if "SKILL:articulated" in scopes:
        return "articulated"
    if "SKILL:pick_place" in scopes:
        return "pick_place"
    return "general"


def extract_relation_operators(text: str) -> set[str]:
    """Extract a closed set of general spatial/procedural relation operators from text."""
    toks = scope_tokens(text or "")
    if not toks:
        return set()
    words = set(toks)
    low = " ".join(toks)
    ops: set[str] = set()

    if "between" in words:
        ops.add("between")
    if (
        "beside" in words
        or "next to" in low
        or "adjacent to" in low
        or "near" in words
        or "to the left of" in low
        or "to the right of" in low
    ):
        ops.add("beside")

    has_manip = bool(
        words & {"pick", "put", "place", "take", "retrieve", "grasp", "grab", "set", "move", "insert", "stack"}
    )
    low_no_between = low.replace("in between", "between")
    if _INSIDE_CONTEXT_RE.search(low_no_between) or (
        has_manip and re.search(r"\b(?:in|into|inside)\s+it\b", low_no_between)
    ):
        ops.add("inside")
    low_no_turn_on = re.sub(r"\b(?:turn|switch|flip|toggle|power)\s+on\b", "", low)
    if _ON_TOP_CONTEXT_RE.search(low_no_turn_on) or (
        has_manip and re.search(r"\bon\s+it\b", low_no_turn_on)
    ):
        ops.add("on_top_of")

    has_enclosure = bool(words & _ENCLOSURE_WORDS)
    has_enclosure_or_panel = bool(words & _ENCLOSURE_PANEL_WORDS)

    if "open first" in low or ("open" in words and (has_manip or bool(words & {"and", "then"}))):
        ops.add("open_first")
    if has_enclosure and "inside" in ops and has_manip:
        ops.add("open_first")
    if (has_enclosure_or_panel and "open" in words) or (
        has_enclosure and ("open_first" in ops or ("inside" in ops and has_manip))
    ):
        ops.add("open_enclosure")

    if "close after" in low or "and close" in low or "then close" in low or (
        "close" in words and (has_manip or "open" in words)
    ):
        ops.add("close_after")
    if has_enclosure_or_panel and (bool(words & {"close", "shut"}) or "close_after" in ops):
        ops.add("close_enclosure")

    if (
        "turn on" in low
        or "switch on" in low
        or "flip on" in low
        or "toggle on" in low
        or "power on" in low
        or "activate" in words
    ):
        ops.add("turn_on")
    if (
        "turn off" in low
        or "switch off" in low
        or "flip off" in low
        or "toggle off" in low
        or "power off" in low
        or "deactivate" in words
    ):
        ops.add("turn_off")
    if words & {"stack", "stacking", "stacked"}:
        ops.add("stack")
    if "put both" in low or "both the" in low or "both" in words:
        ops.add("put_both")

    has_two_place_clauses = len(re.findall(r"\b(?:put|place|move|set)\b", low)) >= 2
    has_two_pick_clauses = len(re.findall(r"\b(?:pick|grasp|grab)\b", low)) >= 2
    has_conj_two_objs = ("between" not in words) and bool(_MULTI_OBJ_CONJ_RE.search(low))
    if "put_both" in ops or has_two_place_clauses or has_two_pick_clauses or has_conj_two_objs:
        ops.add("multi_object")

    low_no_on_top = re.sub(r"\bon\s+top\s+of\b", "", low)
    if _VERTICAL_RANK_RE.search(low_no_on_top):
        ops.add("vertical_rank")

    if _COMPARTMENT_REGION_RE.search(low):
        ops.add("compartment_region")
        if has_manip or "in" in words or "into" in words or "inside" in words:
            ops.add("inside")

    if words & {"drawer", "drawers"}:
        ops.add("drawer")
    if words & {"cabinet", "cabinets", "cab", "cupboard"}:
        ops.add("cabinet")
    if words & {"microwave", "microwaves"}:
        ops.add("microwave")
    if words & {"stove", "stoves", "burner", "cooktop"}:
        ops.add("stove")

    return ops & set(VALID_RELATION_OPERATORS)


def diminishing_alpha(iteration: int) -> float:
    """Diminishing trust step size ``alpha_k = max(0.2, 10 / (9 + k))`` for ``k >= 1``."""
    k = max(1, int(iteration))
    return max(0.2, 10.0 / (9.0 + float(k)))


def extract_intent_terms(instruction: str) -> tuple[str, ...]:
    """Extract sorted normalized content terms (nouns/adjectives/spatial anchors) from an instruction."""
    toks = scope_tokens(instruction or "")
    terms = {
        t for t in toks
        if len(t) >= 2 and not t.isdigit() and t not in _INTENT_STOPWORDS
    }
    return tuple(sorted(terms))


def extract_semantic_tokens(text: str) -> tuple[set[str], set[str], set[str]]:
    """Map free-form instruction text into general ``(action_verbs, object_roles, operators)`` sets."""
    # Split camelCase / PascalCase / acronyms / delimiters into plain lowercase words.
    toks = scope_tokens(text or "")
    words = set(toks)
    low = " ".join(toks)
    verbs: set[str] = set()
    roles: set[str] = set()
    push_actuator_hit = bool(_PUSH_ACTUATOR_RE.search(low))
    if push_actuator_hit:
        verbs.add("press")
    low_for_push = _PUSH_SHUT_OR_SLIDE_OPEN_RE.sub("", _PUSH_ACTUATOR_RE.sub("", low))
    words_for_push = set(low_for_push.split())
    for canon, syns in _VERB_SYNONYMS.items():
        if canon == "push":
            if any((s.replace("_", " ") in low_for_push if "_" in s else s in words_for_push) for s in syns):
                verbs.add(canon)
        else:
            if any((s.replace("_", " ") in low if "_" in s else s in words) for s in syns):
                verbs.add(canon)
    for canon, syns in _ROLE_SYNONYMS.items():
        if any((s.replace("_", " ") in low if "_" in s else s in words) for s in syns):
            roles.add(canon)
    if verbs & {"pick", "place", "push", "handover"}:
        roles.add("graspable")
    operators = extract_relation_operators(text or "")
    return verbs, roles, operators


def embodiment_tags_from_scopes(scopes: list[str] | tuple[str, ...] | set[str]) -> set[str]:
    tags: set[str] = set()
    for sc in scopes:
        raw = str(sc or "").strip()
        if raw.startswith("EMBODIMENT:"):
            tag = raw.split(":", 1)[1].strip().lower()
            if tag in VALID_EMBODIMENT_TAGS:
                tags.add(tag)
        else:
            low = raw.lower()
            if low in VALID_EMBODIMENT_TAGS:
                tags.add(low)
    return tags


def make_card_id(
    action_verbs: list[str],
    object_roles: list[str],
    stages: list["WorkflowStage"],
    *,
    operators: list[str] | tuple[str, ...] = (),
    intent_terms: list[str] | tuple[str, ...] = (),
    source: str = "zero_demo",
) -> str:
    """Deterministic content-addressed card ID ``wicl-<12hex>``.

    Includes sorted ``operators`` when present so tasks with different relational structure
    (e.g. ``between`` vs ``drawer``+``inside``) never collide into the same card ID.
    Includes sorted ``intent_terms`` when present (Track A task-intent scoping) so distinct
    within-task intents receive dedicated, rehearseable cards while Track B cross-task cards
    (``intent_terms == ()``) keep unchanged digests.
    Non-``zero_demo`` sources (such as ``s1_replay``) include ``source`` in the digest so
    trajectory-mined cards enrich or supersede ``zero_demo`` foundation cards without silent
    ID collisions.
    """
    payload: dict[str, Any] = {
        "verbs": sorted(set(action_verbs)),
        "roles": sorted(set(object_roles)),
        "stages": [s.action_family for s in stages],
    }
    norm_ops = sorted({str(op).strip().lower() for op in operators if str(op).strip()})
    if norm_ops:
        payload["operators"] = norm_ops
    norm_intent = sorted({str(t).strip().lower() for t in intent_terms if str(t).strip()})
    if norm_intent:
        payload["intent_terms"] = norm_intent
    if source and source != "zero_demo":
        payload["source"] = source
    sig = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return CARD_ID_PREFIX + hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]


@dataclasses.dataclass
class RelativeParam:
    """One bounded relative geometric or operational parameter with a trust radius."""

    name: str
    value: float
    min_val: float
    max_val: float
    trust_radius: float

    def clamp(self, raw: float) -> float:
        return round(max(float(self.min_val), min(float(self.max_val), float(raw))), 4)

    def update(self, proposed: float, iteration: int = 1) -> "RelativeParam":
        """Apply ``alpha_k`` interpolation and trust-radius clamping around the current value."""
        alpha = diminishing_alpha(iteration)
        raw_delta = alpha * (float(proposed) - float(self.value))
        tr = abs(float(self.trust_radius))
        clamped_delta = max(-tr, min(tr, raw_delta))
        new_val = self.clamp(float(self.value) + clamped_delta)
        return RelativeParam(
            name=self.name,
            value=new_val,
            min_val=float(self.min_val),
            max_val=float(self.max_val),
            trust_radius=tr,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": round(float(self.value), 4),
            "min_val": round(float(self.min_val), 4),
            "max_val": round(float(self.max_val), 4),
            "trust_radius": round(float(self.trust_radius), 4),
        }

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> "RelativeParam":
        return cls(
            name=str(data.get("name") or name).strip(),
            value=float(data["value"]),
            min_val=float(data["min_val"]),
            max_val=float(data["max_val"]),
            trust_radius=float(data["trust_radius"]),
        )


def default_relative_params() -> dict[str, RelativeParam]:
    """Bounded, embodiment-relative geometric defaults (zero world coordinates)."""
    return {
        "approach_clearance_m": RelativeParam("approach_clearance_m", 0.08, 0.03, 0.20, 0.03),
        "grasp_height_frac": RelativeParam("grasp_height_frac", 0.50, 0.15, 0.95, 0.10),
        "post_grasp_lift_m": RelativeParam("post_grasp_lift_m", 0.12, 0.04, 0.25, 0.04),
        "release_height_margin_m": RelativeParam("release_height_margin_m", 0.02, 0.005, 0.08, 0.015),
        "post_place_retract_m": RelativeParam("post_place_retract_m", 0.20, 0.10, 0.35, 0.04),
        "axial_seating_step_m": RelativeParam("axial_seating_step_m", 0.015, 0.005, 0.04, 0.008),
        "standoff_distance_m": RelativeParam("standoff_distance_m", 0.45, 0.25, 0.75, 0.08),
        "articulation_step_m": RelativeParam("articulation_step_m", 0.08, 0.02, 0.20, 0.03),
    }


def _pick_relative_params(*names: str) -> dict[str, RelativeParam]:
    defaults = default_relative_params()
    return {name: defaults[name] for name in names if name in defaults}


@dataclasses.dataclass
class WorkflowStage:
    """One ordered stage inside a :class:`WorkflowCard`."""

    goal: str
    arm_policy: str
    action_family: str
    postcondition: str

    def to_dict(self) -> dict[str, str]:
        return {
            "goal": self.goal,
            "arm_policy": self.arm_policy,
            "action_family": self.action_family,
            "postcondition": self.postcondition,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowStage":
        return cls(
            goal=str(data.get("goal", "")).strip(),
            arm_policy=str(data.get("arm_policy", "closer_free_arm")).strip(),
            action_family=str(data.get("action_family", "observe")).strip().lower(),
            postcondition=str(data.get("postcondition", "")).strip(),
        )


@dataclasses.dataclass
class WorkflowCard:
    """One Stage B semantic workflow memory card with relative geometric parameters."""

    card_id: str
    action_verbs: list[str]
    object_roles: list[str]
    embodiment_tags: list[str]
    stages: list[WorkflowStage]
    params: dict[str, RelativeParam] = dataclasses.field(default_factory=dict)
    operators: list[str] = dataclasses.field(default_factory=list)
    lessons: list[str] = dataclasses.field(default_factory=list)
    intent_terms: tuple[str, ...] = ()
    status: str = "probation"
    helpful: int = 0
    harmful: int = 0
    uncited_rounds: int = 0
    revisions: int = 0
    source: str = "zero_demo"  # "zero_demo" | "s1_replay" | "foundation"
    foundation: bool = False

    def __post_init__(self) -> None:
        if self.intent_terms:
            self.intent_terms = tuple(sorted({str(t).strip().lower() for t in self.intent_terms if str(t).strip()}))
        else:
            self.intent_terms = ()

    def render_block(self) -> str:
        ops_part = f" | ops={','.join(self.operators)}" if self.operators else ""
        header = (
            f"### [{self.card_id}] verbs={','.join(self.action_verbs)} | "
            f"roles={','.join(self.object_roles)}{ops_part} | body={','.join(self.embodiment_tags) or 'any'}"
        )
        lines = [header]
        for idx, st in enumerate(self.stages, start=1):
            lines.append(
                f"  {idx}. ({st.action_family}, arm={st.arm_policy}) {st.goal} -> CHECK: {st.postcondition}"
            )
        if self.lessons:
            lines.append("  pitfalls: " + "; ".join(s.strip().rstrip(".") for s in self.lessons[:4] if s.strip()))
        if self.params:
            p_str = ", ".join(f"{k}={v.value:.3f}" for k, v in sorted(self.params.items()))
            lines.append(f"  relative_params: {p_str}")
        return "\n".join(lines)

    def render_compact_block(self, *, max_tokens: int = 320) -> str:
        """Fit optional lessons around the required actions and checks."""
        ops_part = f" ops={','.join(self.operators)}" if self.operators else ""
        lines = [
            f"### [{self.card_id}] ({'/'.join(self.action_verbs)}){ops_part}",
            (
                "  rules: Wrap run_code in { ... } (never top-level const/let/return). "
                "NEVER write pixel/PNG/ASCII/cv2/PIL decoders. "
                "If peer labels are generic/uncertain, call ego_capture_cameras() "
                "and inspect the attached view next turn before picking."
            ),
        ]
        single_arm = self.embodiment_tags == ["tabletop"]
        for idx, st in enumerate(self.stages, start=1):
            goal_s = st.goal.strip().rstrip(".")
            post_s = st.postcondition.strip().rstrip(".")
            arm_part = "" if single_arm else f"[{st.arm_policy}]"
            lines.append(f"  {idx}. {st.action_family}{arm_part}: {goal_s} -> {post_s}")
        params_line = ""
        if self.params:
            p_str = ", ".join(f"{k}={v.value:.3f}" for k, v in sorted(self.params.items()))
            params_line = f"  params: {p_str}"
        lesson_items = [s.strip().rstrip(".") for s in self.lessons[:4] if s.strip()]
        existing_blob = " ".join(lesson_items).lower()
        for op_hint in operator_workflow_lessons(self.operators):
            clean_hint = op_hint.strip().rstrip(".")
            key_markers = (
                ("alignto", "alignto" in clean_hint.lower()),
                ("vertical=", "vertical=" in clean_hint.lower()),
                ("never roof/top", "never roof/top" in clean_hint.lower()),
                ("sequential:", "sequential:" in clean_hint.lower()),
            )
            already_covered = any(marker in existing_blob for marker, active in key_markers if active)
            if not already_covered and clean_hint.lower() not in existing_blob:
                lesson_items.append(clean_hint)
                existing_blob = f"{existing_blob} {clean_hint.lower()}"
        if lesson_items:
            fitted: list[str] = []
            for item in lesson_items:
                trial = "  pitfalls: " + "; ".join([*fitted, item])
                trial_lines = [*lines, trial, *([params_line] if params_line else [])]
                if approx_tokens("\n".join(trial_lines)) <= max_tokens:
                    fitted.append(item)
            if fitted:
                lines.append("  pitfalls: " + "; ".join(fitted))
        if params_line:
            lines.append(params_line)
        return "\n".join(lines)

    def active_param_values(self) -> dict[str, float]:
        return {k: round(float(v.value), 4) for k, v in sorted(self.params.items())}

    def approx_tokens(self) -> int:
        return approx_tokens(self.render_block())

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "card_id": self.card_id,
            "action_verbs": list(self.action_verbs),
            "object_roles": list(self.object_roles),
            "operators": list(self.operators),
            "embodiment_tags": list(self.embodiment_tags),
            "stages": [s.to_dict() for s in self.stages],
            "params": {k: v.to_dict() for k, v in self.params.items()},
            "status": self.status,
            "helpful": int(self.helpful),
            "harmful": int(self.harmful),
            "uncited_rounds": int(self.uncited_rounds),
            "revisions": int(self.revisions),
            "source": self.source,
        }
        if self.lessons:
            out["lessons"] = list(self.lessons)
        if self.intent_terms:
            out["intent_terms"] = list(self.intent_terms)
        if self.foundation:
            out["foundation"] = True
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowCard":
        raw_params = data.get("params") or {}
        if not isinstance(raw_params, dict) or not all(isinstance(v, dict) for v in raw_params.values()):
            raise ValueError("workflow card params must map names to relative parameters")
        params = {key: RelativeParam.from_dict(key, value) for key, value in raw_params.items()}
        return cls(
            card_id=str(data["card_id"]).strip(),
            action_verbs=[str(v).strip().lower() for v in (data.get("action_verbs") or []) if str(v).strip()],
            object_roles=[str(r).strip().lower() for r in (data.get("object_roles") or []) if str(r).strip()],
            operators=sorted({str(op).strip().lower() for op in (data.get("operators") or []) if str(op).strip()}),
            embodiment_tags=[str(t).strip().lower() for t in (data.get("embodiment_tags") or []) if str(t).strip()],
            stages=[WorkflowStage.from_dict(s) for s in (data.get("stages") or [])],
            params=params,
            lessons=[str(x).strip() for x in (data.get("lessons") or []) if str(x).strip()],
            intent_terms=tuple(sorted({str(t).strip().lower() for t in (data.get("intent_terms") or ()) if str(t).strip()})),
            status=str(data.get("status", "probation")).strip().lower(),
            helpful=int(data.get("helpful", 0) or 0),
            harmful=int(data.get("harmful", 0) or 0),
            uncited_rounds=int(data.get("uncited_rounds", 0) or 0),
            revisions=int(data.get("revisions", 0) or 0),
            source=str(data.get("source", "zero_demo")).strip(),
            foundation=bool(data.get("foundation", False)),
        )


def card_signature(card: "WorkflowCard") -> str:
    """Canonical content of a card (excluding lifecycle counters) used to detect no-op revisions."""
    payload: dict[str, Any] = {
        "verbs": card.action_verbs,
        "roles": card.object_roles,
        "operators": sorted(set(card.operators)),
        "body": card.embodiment_tags,
        "stages": [s.to_dict() for s in card.stages],
        "lessons": list(card.lessons),
        "params": {k: v.to_dict() for k, v in sorted(card.params.items())},
    }
    if card.intent_terms:
        payload["intent_terms"] = list(card.intent_terms)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def merge_card_revision(
    base_card: WorkflowCard,
    *,
    proposed_params: dict[str, float] | None = None,
    extra_stages: list[WorkflowStage] | None = None,
    stage_postconditions: dict[str, str] | None = None,
    add_lessons: list[str] | None = None,
    prioritize_lessons: bool = False,
    iteration: int | None = None,
) -> WorkflowCard:
    """Return a revised card applying ``alpha_k`` trust-radius updates to relative parameters.

    ``k`` defaults to ``base_card.revisions + 1`` so the step size keeps shrinking across
    rehearsal rounds; ``revisions`` only advances when the card content actually changed.
    """
    revised = copy.deepcopy(base_card)
    k = (base_card.revisions + 1) if iteration is None else max(1, int(iteration))
    if proposed_params:
        for pname, pval in proposed_params.items():
            if pname in revised.params:
                revised.params[pname] = revised.params[pname].update(float(pval), iteration=k)
    if extra_stages:
        existing_fams = [s.action_family for s in revised.stages]
        for st in extra_stages:
            if st.action_family not in existing_fams:
                revised.stages.append(st)
    if stage_postconditions:
        for fam, post in stage_postconditions.items():
            clean_post = str(post or "").strip()[:120]
            if not clean_post:
                continue
            for st in revised.stages:
                if st.action_family == fam:
                    st.postcondition = clean_post
                    break
    if add_lessons:
        existing_lower = {x.strip().lower() for x in revised.lessons}
        for lesson in add_lessons:
            clean_l = str(lesson or "").strip()[:155]
            if not clean_l or clean_l.lower() in existing_lower:
                continue
            if prioritize_lessons:
                revised.lessons = [clean_l, *revised.lessons][:4]
                existing_lower.add(clean_l.lower())
            elif len(revised.lessons) < 4:
                revised.lessons.append(clean_l)
                existing_lower.add(clean_l.lower())
    revised.revisions = k if card_signature(revised) != card_signature(base_card) else base_card.revisions
    return revised


@dataclasses.dataclass
class WorkflowLibrary:
    """A versioned collection of workflow cards for inference."""

    version: int = 1
    format: str = LIBRARY_FORMAT
    method: str = WICL_METHOD
    cards: list[WorkflowCard] = dataclasses.field(default_factory=list)
    history: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    @property
    def version_tag(self) -> str:
        return wicl_version_tag(self.version)

    def clone(self) -> "WorkflowLibrary":
        return copy.deepcopy(self)

    def by_id(self) -> dict[str, WorkflowCard]:
        return {c.card_id: c for c in self.cards}

    def upsert(self, card: WorkflowCard) -> None:
        for idx, cur in enumerate(self.cards):
            if cur.card_id == card.card_id:
                self.cards[idx] = card
                return
        self.cards.append(card)

    @staticmethod
    def _semantic_query_context(
        instruction: str,
        scopes: list[str] | tuple[str, ...] | set[str] = (),
    ) -> tuple[set[str], set[str], set[str], set[str]]:
        q_verbs, q_roles, q_ops = extract_semantic_tokens(instruction)
        q_emb = embodiment_tags_from_scopes(scopes)
        if not q_verbs:
            if "SKILL:articulated" in scopes:
                q_verbs.update({"open", "close", "press"})
            if "SKILL:pick_place" in scopes:
                q_verbs.update({"pick", "place"})
        if not q_roles:
            if "SKILL:articulated" in scopes:
                q_roles.update({"articulated_enclosure", "hinged_panel", "sliding_part", "control_actuator"})
            if "SKILL:pick_place" in scopes:
                q_roles.update({"graspable", "support_surface"})
        return q_verbs, q_roles, q_emb, q_ops

    @staticmethod
    def injection_eligibility(
        instruction: str,
        scopes: list[str] | tuple[str, ...] | set[str] = (),
        *,
        top_score: float = 0.0,
        min_match_score: float = 1.50,
    ) -> tuple[bool, int]:
        """Decide selective WorkflowCard injection purely from instruction structure & capability scopes.

        Returns ``(eligible, effective_top_k)``. Short single-verb/single-role tabletop intents
        receive no card; complex articulated/container/mobile/bimanual/relational intents receive
        at most 1; compound multi-action intents may receive up to 2.
        """
        raw_verbs, raw_roles, raw_ops = extract_semantic_tokens(instruction)
        q_verbs, q_roles, q_emb, _ = WorkflowLibrary._semantic_query_context(instruction, scopes)
        toks = scope_tokens(instruction or "")
        tok_set = set(toks)
        has_compound_connector = bool(
            len(toks) >= 5
            and (tok_set & {"and", "then", "before", "after", "while", "until"})
        )
        compound_intent = (
            len(raw_verbs) >= 2
            or has_compound_connector
            or (len(raw_roles) >= 2 and bool(raw_verbs) and len(toks) >= 5)
        )
        high_complexity = (
            bool(raw_ops)
            or bool(
                q_roles
                & {
                    "articulated_enclosure",
                    "hinged_panel",
                    "sliding_part",
                    "control_actuator",
                    "container",
                    "fastener",
                    "drawer",
                    "door",
                    "handle",
                    "button",
                }
            )
            or bool(q_verbs & {"open", "close", "handover", "mate"})
            or ("SKILL:articulated" in scopes)
            or bool(q_emb & {"mobile", "bimanual", "humanoid"})
        )
        if not (compound_intent or high_complexity):
            return False, 0
        if float(top_score) < float(min_match_score):
            return False, 0
        return True, (2 if compound_intent else 1)

    def _retrieve_scored_cards(
        self,
        instruction: str,
        scopes: list[str] | tuple[str, ...] | set[str] = (),
        *,
        top_k: int = 2,
        exclude_sources: tuple[str, ...] | list[str] | set[str] = (),
    ) -> list[tuple[float, WorkflowCard]]:
        if top_k <= 0:
            return []
        q_verbs, q_roles, q_emb, q_ops = self._semantic_query_context(instruction, scopes)
        q_cf = compound_operator_features(q_ops)
        q_intent = set(extract_intent_terms(instruction))

        scored: list[tuple[float, str, WorkflowCard]] = []
        prereq_scored: list[tuple[float, str, WorkflowCard]] = []
        for card in self.cards:
            if card.status == "retired" or card.status not in VALID_STATUSES:
                continue
            if exclude_sources and card.source in exclude_sources:
                continue
            c_verbs = set(card.action_verbs)
            v_inter = len(q_verbs & c_verbs)
            v_ov = v_inter / float(max(1, len(c_verbs)))
            v_q_rec = (v_inter / float(len(q_verbs))) if q_verbs else 0.0
            r_ov = len(q_roles & set(card.object_roles)) / float(max(1, len(card.object_roles)))
            c_ops = set(card.operators)
            op_inter = len(q_ops & c_ops) if (q_ops and c_ops) else 0
            if v_ov == 0 and r_ov == 0 and op_inter == 0:
                continue
            if (q_verbs & c_verbs) == {"press"} and q_roles and r_ov == 0 and op_inter == 0:
                # "push" on a pure loose graspable object (no control/container role) is not button/lever actuation.
                continue
            if q_verbs == {"push"} and "push" not in c_verbs and "press" in c_verbs:
                # Sliding/pushing an object across a support surface is never control-actuator pressing.
                continue
            unwanted_actuation = (
                bool(c_ops & {"turn_on", "turn_off"})
                and not bool(q_ops & {"turn_on", "turn_off"})
                and "press" not in q_verbs
            )
            if unwanted_actuation and v_ov == 0:
                continue
            if (
                ("drawer" in q_ops or "open_enclosure" in q_ops)
                and "inside" in q_ops
                and "cabinet" in c_ops
                and "on_top_of" in c_ops
                and not (c_ops & {"drawer", "inside", "open_enclosure", "open_first"})
            ):
                # Never collapse an enclosed drawer-interior query onto a cabinet roof-placement card.
                continue
            is_enclosure_prereq = False
            if q_verbs and card.action_verbs and v_ov == 0 and op_inter == 0:
                shared_roles = q_roles & set(card.object_roles)
                is_enclosure_prereq = (
                    bool(q_verbs & {"pick", "place"})
                    and bool(c_verbs & {"open", "close"})
                    and bool(shared_roles & {"container", "articulated_enclosure", "hinged_panel", "sliding_part"})
                    and (bool(q_roles & {"articulated_enclosure", "hinged_panel", "sliding_part"}) or "SKILL:articulated" in scopes)
                )
                if not is_enclosure_prereq:
                    continue
            e_set = set(card.embodiment_tags)
            e_ov = (len(q_emb & e_set) / float(len(e_set))) if (q_emb and e_set) else (0.5 if not e_set else 0.0)
            if is_enclosure_prereq:
                verb_score = 0.0
            elif q_verbs:
                missing_verbs = len(q_verbs - c_verbs)
                verb_score = 2.0 * (0.4 * v_ov + 0.6 * v_q_rec)
                if missing_verbs == 0:
                    verb_score += 1.0
                else:
                    verb_score -= 1.25 * (missing_verbs / float(len(q_verbs)))
            else:
                verb_score = 2.0 * v_ov
            if c_ops and q_ops:
                if op_inter > 0:
                    op_jaccard = op_inter / float(len(q_ops | c_ops))
                    op_q_rec = op_inter / float(len(q_ops))
                    op_c_rec = op_inter / float(len(c_ops))
                    op_score = 3.0 * (0.45 * op_jaccard + 0.35 * op_q_rec + 0.20 * op_c_rec)
                    if q_ops.issubset(c_ops):
                        op_score += 0.6
                else:
                    op_score = -0.75
            elif c_ops and not q_ops:
                op_score = -0.40
            else:
                op_score = 0.0

            if unwanted_actuation:
                op_score -= 1.50

            c_cf = compound_operator_features(c_ops)
            compound_bonus = 0.0
            if q_cf:
                cf_inter = len(q_cf & c_cf)
                cf_missing = len(q_cf - c_cf)
                cf_extra = len(c_cf - q_cf)
                if cf_inter > 0:
                    compound_bonus += 1.8 * cf_inter
                    if q_cf.issubset(c_cf):
                        compound_bonus += 0.6
                if cf_missing > 0:
                    compound_bonus -= 1.2 * (cf_missing / float(len(q_cf)))
                if cf_extra > 0:
                    compound_bonus -= 0.35 * cf_extra
            elif c_cf:
                compound_bonus -= min(0.90, 0.45 * len(c_cf))

            intent_bonus = 0.0
            if card.intent_terms:
                c_intent = set(card.intent_terms)
                if q_intent:
                    intent_jaccard = len(q_intent & c_intent) / float(max(1, len(q_intent | c_intent)))
                    if intent_jaccard >= 0.5:
                        intent_bonus = 3.5 * intent_jaccard
                    elif intent_jaccard < 0.4:
                        intent_bonus = -2.0
                else:
                    intent_bonus = -2.0

            score = verb_score + 1.5 * r_ov + 1.0 * e_ov + op_score + compound_bonus + intent_bonus
            if score <= 0.0:
                continue
            status_bonus = 0.25 if card.status == "active" else 0.0
            source_bonus = 0.15 if (card.source == "s1_replay" and op_score >= 0.0 and v_ov > 0.0) else 0.0
            help_bonus = max(-0.5, min(0.5, 0.1 * (card.helpful - card.harmful)))
            total_sc = score + status_bonus + source_bonus + help_bonus
            item = (-total_sc, card.card_id, card)
            scored.append(item)
            if is_enclosure_prereq:
                prereq_scored.append(item)

        scored.sort(key=lambda item: (item[0], item[1]))
        chosen = [(-neg_sc, card) for neg_sc, _, card in scored[:top_k]]
        if (
            top_k >= 2
            and len(chosen) >= top_k
            and prereq_scored
            and not any(set(c.action_verbs) & {"open", "close"} for _, c in chosen)
        ):
            prereq_scored.sort(key=lambda item: (item[0], item[1]))
            chosen[top_k - 1] = (-prereq_scored[0][0], prereq_scored[0][2])
        return chosen

    def retrieve_cards(
        self,
        instruction: str,
        scopes: list[str] | tuple[str, ...] | set[str] = (),
        *,
        top_k: int = 2,
        exclude_sources: tuple[str, ...] | list[str] | set[str] = (),
    ) -> list[WorkflowCard]:
        """Deterministic semantic retrieval over operator + verb + object-role + embodiment-tag overlap.

        Accepts either full scope lists (``["GLOBAL", "EMBODIMENT:tabletop"]``) or bare embodiment
        tags (``["tabletop"]``). A card needs at least one shared operator, action verb, or object
        role; embodiment tags alone never retrieve a card. Cards whose ``source`` is in
        ``exclude_sources`` are skipped.
        """
        return [
            card
            for _, card in self._retrieve_scored_cards(
                instruction, scopes, top_k=top_k, exclude_sources=exclude_sources
            )
        ]

    def render_context(
        self,
        instruction: str,
        scopes: list[str] | tuple[str, ...] | set[str] = (),
        *,
        top_k: int = 2,
        token_budget: int = 750,
        exclude_sources: tuple[str, ...] | list[str] | set[str] = (),
        selective: bool = True,
        compact: bool = True,
        compact_only: bool = False,
        min_match_score: float = 1.50,
    ) -> tuple[str, list[str]]:
        """Render eligible retrieved cards into a static prefix-cache-friendly block.

        When ``compact_only=True``, emits a crisp deployment block (<=350 tokens) without verbose
        advisory disclaimers so reasoning models spend budget on live perception and geometry.
        """
        eff_top_k = 1 if compact_only else top_k
        eff_budget = min(int(token_budget), 350) if compact_only else int(token_budget)
        scored_cards = self._retrieve_scored_cards(
            instruction, scopes, top_k=eff_top_k, exclude_sources=exclude_sources
        )
        if not scored_cards:
            return "", []
        if selective:
            eligible, cap_k = self.injection_eligibility(
                instruction,
                scopes,
                top_score=scored_cards[0][0],
                min_match_score=min_match_score,
            )
            if not eligible:
                return "", []
            scored_cards = [
                (sc, c) for sc, c in scored_cards[: min(eff_top_k, cap_k)] if sc >= float(min_match_score)
            ]
            if not scored_cards:
                return "", []
        if compact_only:
            lines = [f"[WORLD-ICL WORKFLOW LIBRARY {self.version_tag}]"]
        else:
            lines = [
                f"[WORLD-ICL WORKFLOW LIBRARY {self.version_tag}]",
                (
                    "Optional prior workflow patterns (advisory only — verify against live ego_state/ego_query, "
                    "freely ignore whenever unnecessary, cite [wicl-...] when applied):"
                ),
            ]
        used = 0
        included: list[str] = []
        for _, card in scored_cards:
            blk = (
                card.render_compact_block(max_tokens=min(eff_budget, 320))
                if (compact or compact_only)
                else card.render_block()
            )
            cost = approx_tokens(blk)
            if used + cost > eff_budget:
                continue
            lines.append(blk)
            included.append(card.card_id)
            used += cost
        if not included:
            return "", []
        lines.append("[/WORLD-ICL WORKFLOW LIBRARY]")
        return "\n".join(lines), included

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "version": int(self.version),
            "version_tag": self.version_tag,
            "format": self.format,
            "cards": [c.to_dict() for c in self.cards],
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowLibrary":
        return cls(
            version=int(data.get("version", 1)),
            format=str(data.get("format", LIBRARY_FORMAT)),
            method=str(data.get("method") or WICL_METHOD),
            cards=[WorkflowCard.from_dict(c) for c in (data.get("cards") or [])],
            history=list(data.get("history") or []),
        )


def _foundation_card(
    action_verbs: list[str],
    object_roles: list[str],
    embodiment_tags: list[str],
    stages: list[WorkflowStage],
    param_names: tuple[str, ...],
) -> WorkflowCard:
    return WorkflowCard(
        card_id=make_card_id(action_verbs, object_roles, stages, source="zero_demo"),
        action_verbs=action_verbs,
        object_roles=object_roles,
        embodiment_tags=embodiment_tags,
        stages=stages,
        params=_pick_relative_params(*param_names),
        status="active",
        source="zero_demo",
        foundation=True,
    )


def build_foundation_library() -> WorkflowLibrary:
    """Return the built-in, task-independent workflow cards."""
    cards = [
        # 1. Open container / tabletop precision place
        _foundation_card(
            action_verbs=["pick", "place"],
            object_roles=["graspable", "container", "support_surface"],
            embodiment_tags=["tabletop", "humanoid", "bimanual"],
            stages=[
                WorkflowStage(
                    "Select target and destination before picking by category, color, and requested spatial relation via ego_query and ego_state",
                    "any_free_arm",
                    "observe",
                    "Target object and destination container or support are localized",
                ),
                WorkflowStage(
                    "Run macro pick and wait via skill_wait until terminal; leave arm omitted or 'auto' so the runtime routes to the destination-container arm automatically",
                    "closer_free_arm",
                    "pick",
                    "Terminal macro pick receipt confirms holding without body_stop interruption",
                ),
                WorkflowStage(
                    "Run macro place onto destination and wait via skill_wait until terminal (runtime handles interior release and clearance)",
                    "active_holding_arm",
                    "place",
                    "Macro place reaches terminal succeeded without roll-out failure",
                ),
                WorkflowStage(
                    "NEVER finish or send a final reply while currentSkill.state is running; skill_wait until succeeded/failed. Finish only after succeeded and placement checks pass; recover after failed or roll-out",
                    "any_free_arm",
                    "verify",
                    "Object rests on or inside destination after terminal succeeded",
                ),
            ],
            param_names=("approach_clearance_m", "post_grasp_lift_m", "release_height_margin_m", "post_place_retract_m"),
        ),
        # 2. Articulated enclosure, lever & button control workflow
        _foundation_card(
            action_verbs=["open", "close", "press"],
            object_roles=["articulated_enclosure", "hinged_panel", "sliding_part", "control_actuator", "container"],
            embodiment_tags=["mobile", "tabletop", "humanoid"],
            stages=[
                WorkflowStage(
                    "Query current tracks first. For articulated enclosures select the main hinged/sliding panel or its attached front, never a loose flat slab. For controls localize the lever or visible button/pad",
                    "empty_gripper",
                    "observe",
                    "Target control actuator or articulated enclosure (not a loose flat slab) is localized",
                ),
                WorkflowStage(
                    "Use open/close on the attached enclosure front or main hinged/sliding part. For levers open activates and close deactivates. For visible buttons/pads use pick or close on that control element, never its enclosure body. Use skill_wait",
                    "empty_gripper",
                    "open",
                    "Observe the requested gap, flush edge or control response. Retry once only if visibly unchanged and aim corrected",
                ),
                WorkflowStage(
                    "When transferring items, run macro pick and macro place directly once the enclosure is open, waiting until terminal",
                    "active_holding_arm",
                    "place",
                    "Macro transfer into or out of enclosure reaches terminal succeeded",
                ),
                WorkflowStage(
                    "NEVER finish or send a final reply while currentSkill.state is running; skill_wait until succeeded/failed. Resolve partial_warning or unverified actuation before finishing; on failed, recover",
                    "any_free_arm",
                    "verify",
                    "Every requested actuation or enclosure state is observed; contact or displacement alone is insufficient",
                ),
            ],
            param_names=("articulation_step_m", "standoff_distance_m", "post_place_retract_m"),
        ),
        # 3. Unsegmented visual marker transfer
        _foundation_card(
            action_verbs=["pick", "place"],
            object_roles=["graspable", "support_surface"],
            embodiment_tags=["tabletop"],
            stages=[
                WorkflowStage(
                    "Grasp target object first using macro pick with arm omitted or 'auto', waiting via skill_wait until terminal",
                    "closer_free_arm",
                    "pick",
                    "holding is true in ego_state after terminal macro pick",
                ),
                WorkflowStage(
                    "If destination entity is present in ego_state, complete transfer directly with macro place and wait until terminal",
                    "active_holding_arm",
                    "place",
                    "Macro place reaches destination when segmented target exists",
                ),
                WorkflowStage(
                    "Only after macro failures or when holding with an absent visual goal, query surfaced atomicApi color-blobs for reliable 3D",
                    "active_holding_arm",
                    "slow_path",
                    "Resolved 3D goal has valid depth/parallax and excludes robot arm links",
                ),
                WorkflowStage(
                    "Complete goal transfer once reliable 3D is resolved; never write raw image decoders or python3",
                    "any_free_arm",
                    "verify",
                    "Payload settles at resolved destination cleanly",
                ),
            ],
            param_names=("approach_clearance_m", "post_grasp_lift_m", "release_height_margin_m", "post_place_retract_m"),
        ),
        # 4. Bimanual handover
        _foundation_card(
            action_verbs=["handover"],
            object_roles=["graspable"],
            embodiment_tags=["bimanual"],
            stages=[
                WorkflowStage(
                    "Grasp target object using macro pick (arm omitted or 'auto') and wait via skill_wait until terminal without calling body_stop",
                    "closer_free_arm",
                    "pick",
                    "Source arm reports holding true after terminal macro pick",
                ),
                WorkflowStage(
                    "Transfer payload by calling macro pick on the held entity with the opposite free receiving arm, waiting via skill_wait until terminal",
                    "opposite_free_arm",
                    "handover",
                    "Macro pick transfer succeeds with receiving arm holding confirmed",
                ),
                WorkflowStage(
                    "If final placement is requested, run macro place from the receiving arm and wait until terminal; use atomic recovery only after an actual macro failure",
                    "active_holding_arm",
                    "place",
                    "If placement is requested, the receiving arm is empty and the payload is observed stably on the requested support",
                ),
                WorkflowStage(
                    "Confirm receiving-arm possession and every requested final support relation before finishing",
                    "any_free_arm",
                    "verify",
                    "Receiving-arm possession is confirmed before release; every requested final support relation is observed",
                ),
            ],
            param_names=("approach_clearance_m", "post_grasp_lift_m", "post_place_retract_m"),
        ),
        # 5. Bimanual coaxial mate & insertion
        _foundation_card(
            action_verbs=["mate"],
            object_roles=["fastener", "graspable"],
            embodiment_tags=["bimanual"],
            stages=[
                WorkflowStage(
                    "Acquire complementary parts using macro pick calls with unobstructed arms, waiting via skill_wait until terminal",
                    "dual_coordinated",
                    "pick",
                    "Both required mating parts are held securely prior to assembly",
                ),
                WorkflowStage(
                    "Run macro assemble_onto (or macro place onto held socket) and wait via skill_wait until terminal",
                    "dual_coordinated",
                    "mate",
                    "Both arms retain their payloads; observed axial engagement, rather than TCP proximity, confirms seating",
                ),
                WorkflowStage(
                    "If mate reports dropped payload, re-observe and re-pick; for coaxial insertion with live holding, apply bounded strokes only if underseated",
                    "active_holding_arm",
                    "slow_path",
                    "Live holding and observed coaxial seating are verified before completion",
                ),
                WorkflowStage(
                    "Confirm parts remain engaged at socket elevation rather than fallen to the support surface",
                    "any_free_arm",
                    "verify",
                    "Coaxial assembly remains seated with live holding or socket retention",
                ),
            ],
            param_names=("approach_clearance_m", "axial_seating_step_m", "release_height_margin_m"),
        ),
        # 6. Mobile standoff docking & manipulation
        _foundation_card(
            action_verbs=["pick", "place"],
            object_roles=["graspable", "support_surface", "container"],
            embodiment_tags=["mobile"],
            stages=[
                WorkflowStage(
                    "Inspect workspace in ego_state; skip repeat look_around sweeps once target objects are visible",
                    "any_free_arm",
                    "observe",
                    "Target object and destination surface are localized in ego_state",
                ),
                WorkflowStage(
                    "Use macro navigate (or let macro pick/place auto-dock) to reach standoff_distance_m and wait until terminal",
                    "any_free_arm",
                    "navigate",
                    "Base reaches workable standoff for macro manipulation",
                ),
                WorkflowStage(
                    "Run macro pick with arm omitted or 'auto' and wait via skill_wait until terminal without calling body_stop",
                    "closer_free_arm",
                    "pick",
                    "Terminal macro pick succeeds with holding true",
                ),
                WorkflowStage(
                    "Run macro place onto destination and wait until terminal; use atomic recovery only after actual macro failures",
                    "active_holding_arm",
                    "place",
                    "Macro place completes cleanly with runtime retract clearance",
                ),
            ],
            param_names=("standoff_distance_m", "approach_clearance_m", "post_grasp_lift_m", "post_place_retract_m"),
        ),
    ]
    return WorkflowLibrary(
        version=1,
        format=LIBRARY_FORMAT,
        method=WICL_METHOD,
        cards=cards,
        history=[{
            "event": "bootstrap_foundation_library",
            "method": WICL_METHOD,
            "version": 1,
            "version_tag": wicl_version_tag(1),
            "cards": len(cards),
        }],
    )
