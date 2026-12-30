"""Actual proposal loop, workspace edits, rejected draft, retry and process restart."""

import os
import unittest
from unittest.mock import patch

import evolver_session
import roles96
import research_topics
import test_evolver_session as memory
import test_research_session as fixture
import test_research_topics as choices


class TopicProposal(unittest.TestCase):
    def test_bad_unused_tag_cannot_poison_completed_investigation(self):
        rows = [dict(phase="investigate", op=op, tag="libero-12") for op in ("read", "ready")]
        rows.append(dict(phase="investigate", op="fetch", tag="h-r01-libero-8", error=True,
                         result="not for review", finding="bad", path="hidden"))
        projected = list(research_topics._investigation(rows))
        self.assertEqual([r["tag"] for r in projected], ["", "", ""])
        self.assertEqual(rows[0]["tag"], "libero-12")
        self.assertTrue(projected[-1]["error"])
        self.assertNotIn("not for review", str(projected))
        research_topics._check_public_tags(projected)
        with self.assertRaises(ValueError):
            research_topics._check_public_tags(list(research_topics._investigation([dict(rows[-1], error=False)])))

    def test_exhausted_semantic_retries_do_not_cache_a_rejected_slate(self):
        lab = memory.CampaignMemory()
        lab.setUp()
        self.addCleanup(lab.doCleanups)
        self.enterContext(patch.object(roles96, "STATE", lab.root))
        self.enterContext(patch.object(roles96.time, "sleep"))
        entry = choices.option("camera", fixture.TAG)
        lab.reply = dict(options=[entry, entry])

        @evolver_session.tracked
        def run(n, parent, history, targets, baseline):
            return research_topics._checkpoint(n, "topic-options", "evolver-topics",
                                               research_topics.OPTIONS, {"round": n},
                                               research_topics._options_schema([fixture.TAG]), roles96.model)

        args = (1, {}, [], [], {})
        with self.assertRaisesRegex(ValueError, "different questions"):
            run(*args)
        self.assertEqual(len(lab.requests), 3)
        self.assertFalse(roles96.path(1, "topic-options").exists())
        state = roles96.load(lab.state)
        self.assertIn("rejected_topic", state)
        self.assertNotIn("pending", state)
        self.assertNotIn("last", state)
        lab.reply = dict(options=[entry, choices.option("reach", fixture.TAG)])
        self.assertEqual(run(*args), lab.reply)
        self.assertEqual(run(*args), lab.reply)
        self.assertEqual(len(lab.requests), 4)
        self.assertNotIn("rejected_topic", roles96.load(lab.state))

    def test_single_review_reaches_both_revisions_and_is_cached(self):
        lab = fixture.TestResearchSession()
        lab.setUp()
        self.addCleanup(lab.doCleanups)
        self.enterContext(patch.dict(os.environ, RSI_TOPIC_REVIEW="1", RSI_TOPIC_REVIEW_FROM="1",
                                     RSI_EVOLVER_SESSION="ephemeral"))
        actors = fixture.actors
        roles96.save(roles96.path(1, "evidence"), {fixture.TAG: {"success": False}})
        options = choices.alternatives([choices.option(name, fixture.TAG) for name in ("filter", "vocabulary")])
        lab.replies = [
            fixture.INSPECT, ("evolver-topics", dict(options=options)),
            ("verifier-topics", choices.comparison("blocked", "replay")),
            fixture.assessment(),
            fixture.batch(fixture.action("edit", fixture.MODULE, "", old="[:2]"), fixture.WRITE, fixture.RUN),
            fixture.batch(fixture.SUBMIT), fixture.review(False),
            fixture.INSPECT, fixture.assessment(),
            fixture.batch(fixture.action("edit", fixture.MODULE, "return list(dict.fromkeys(words))",
                                         old="return words"), fixture.WRITE, fixture.RUN),
            fixture.batch(fixture.SUBMIT), fixture.review(),
        ]
        outcome = lab.propose()
        journal = roles96.STATE / "research/r01-draft/log.json"
        self.assertEqual(roles96.load(journal)[0]["topic_history_version"], 2)
        self.assertEqual(outcome[1]["decision"], "trial")
        self.assertEqual(lab.diagnostics, [{fixture.MODULE: fixture.DRAFT}, {fixture.MODULE: fixture.REVISION}])
        self.assertEqual(lab.propose(), outcome)
        self.assertFalse(lab.replies)
        self.assertEqual([r for r, _, _ in lab.prompts].count("verifier-topics"), 1)
        self.assertEqual([r for r, _, _ in lab.prompts].count("evolver-topics"), 1)
        digest = set()
        for role, data, _ in lab.prompts[3:]:
            if role == "evolver-research":
                focus = data["topic_review"]
            else:
                focus, = [x["topic_review"] for x in data["history"] if "topic_review" in x]
            self.assertEqual(focus["question"], options[1])
            self.assertEqual(focus["mode"], "experiment")
            self.assertEqual(focus["question"]["scope"], "capability")
            self.assertEqual(focus["assessment"]["test_path"], "replay")
            digest.add(focus["review_sha256"])
        self.assertEqual(len(digest), 1)
        with patch.dict(os.environ, RSI_EVOLVER_SESSION="campaign", RSI_EVOLVER_MODEL="campaign-model"):
            self.assertTrue(evolver_session.active("evolver-topics"))
            self.assertEqual(actors.role_model("evolver-topics"), "campaign-model")
            self.assertFalse(evolver_session.active("verifier-topics"))
