"""Run a Bridge, Universal Plus or Lite episode with independent port scoring."""

from port96 import ROOT, SRC, read, save, start, stop, ready, fingerprint, npu_records
from telemetry import motion_stats
from evidence96 import completion_flags, instruction_hash
from steward_rsi.evolution import memory_context, memory_spec
from steward_rsi.bench_driver import _classify_port_end, INFRA_END_REASONS
import os, sys, threading, subprocess, json, time, shutil, socket, hashlib, traceback, re, collections
from http.server import ThreadingHTTPServer
from contextlib import nullcontext
from pathlib import Path
import argparse

sys.path.insert(0, str(ROOT / "hooks"))
from bridge import Bridge, Handler
from steward.ego import lite_port_motion, plus_bench_hooks
import lite_policy

T = 1800
PROMPTS = {"bridge": "hooks", "universal_plus": "universal", "universal_lite": "lite"}


def engine_name():
    engine = os.environ.get("STEWARD_EGO_ENGINE", "bridge").strip().lower()
    if os.getenv("RSI_NATIVE_CORE") == "1" and engine != "universal_lite":
        raise ValueError("Native RSI must use a pinned explicit Lite revision")
    if engine not in PROMPTS:
        raise ValueError(f"Choose one of {', '.join(PROMPTS)}")
    if engine != "bridge" and (os.getenv("RSI_REV") or os.getenv("RSI_CASE")):
        if (engine != "universal_lite" or os.getenv("RSI_LITE_BIDIRECTIONAL") != "1"
                or os.getenv("STEWARD_LITE_LEGACY_SKILLS") == "1"):
            raise ValueError("RSI requires Bridge or the explicit, opt-in slim Lite engine")
    return engine


def policy(benchmark=None):
    kernel = {
        f"src/steward/ego/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(lite_port_motion.__file__), Path(plus_bench_hooks.__file__))
    }
    if not os.getenv("RSI_REV"):
        if os.getenv("RSI_NATIVE_CORE") == "1":
            raise ValueError("Native RSI trials require a pinned revision")
        info = dict(revision="standalone", engine=engine_name(), policySha256=None, sources=kernel)
        if info["engine"] == "universal_lite":
            info["legacySkills"] = os.getenv("STEWARD_LITE_LEGACY_SKILLS") == "1"
        return "", info
    revision = Path(os.environ["RSI_REV"]).resolve(strict=True)
    files = {"guidance.txt": (revision / "guidance.txt").read_bytes()}
    research = os.getenv("RSI_RESEARCH") == "1"
    patch = revision / "robot.json"
    if patch.is_symlink() or patch.exists() != research:
        raise ValueError("Unpinned research mode")
    if research:
        from research_policy import decode
        from research_runtime import pinned_sources
        files[patch.name] = patch.read_bytes()
        decode(files[patch.name].decode())
        kernel.update(pinned_sources())
    native = os.getenv("RSI_NATIVE_CORE") == "1"
    core_path = revision / "lite_policy_core.py"
    if core_path.is_symlink() or core_path.exists() != native:
        raise ValueError("Unpinned native policy or missing candidate")
    if native:
        from core96 import compile_rules
        from baseline96 import load_baseline, policysha
        files[core_path.name] = core_path.read_bytes()
        compile_rules(files[core_path.name].decode("utf-8"))
        kernel["selected_baseline"] = policysha(load_baseline())
    for name in ("helpers.py", "guards.py"):
        if (revision / name).is_file():
            files[name] = (revision / name).read_bytes()
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    sources = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in (
            "trial.py",
            "port96.py",
            "hooks/bridge.py",
            "hooks/prompt.txt",
            "hooks/port_motion.py",
            "hooks/smoke.py",
            "train_v2.json",
        )
    }
    memory = memory_spec()
    if memory != "off":
        if not benchmark:
            raise ValueError("World-ICL needs an episode benchmark")
        kernel["world_icl"] = memory
    info = dict(revision=revision.name, policySha256=fingerprint(hashes), files=hashes, sources=sources | kernel)
    if memory != "off":
        info["benchmark"] = benchmark
    if research:
        info["researchMode"] = True
    if engine_name() == "universal_lite":
        info.update(engine="universal_lite", legacySkills=False, bidirectional=True)
        if native:
            info["nativeCore"] = True
            info["sources"]["core96.py"] = hashlib.sha256((ROOT / "core96.py").read_bytes()).hexdigest()
            for name in ("lite_policy_core", "lite_core_rules", "universal_objects"):
                rel = f"src/steward/ego/{name}.py"
                info["sources"][rel] = hashlib.sha256((SRC / rel).read_bytes()).hexdigest()
        for root, names in (
            (ROOT, ("lite/prompt.txt","lite_policy.py","dsh/lite_tools.js","hooks/bridge.py")),
            (SRC, ("src/steward/ego/universal_lite.py","src/steward/ego/universal_plus.py",
                   "src/steward/ego/lite_motion.py","src/steward/ego/universal_hooks.py",
                   "src/steward/ego/lite_execution.py","src/steward/ego/lite_execution_policy.py",
                   "src/steward/ego/point_location.py","src/steward/ego/server.py",
                   "src/steward/ego/perception_python.py","dsh/packages/dsh-tool-ego/lib/index.js")),
        ):
            for name in names:
                info["sources"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
        info["sources"]["point_service"] = fingerprint(os.getenv("STEWARD_POINT_SAM_PORT"))
    return files["guidance.txt"].decode("utf8"), info


def rows(f, issues=None):
    if not f.exists():
        if issues is not None:
            issues.add(f.name)
        return []
    out = []
    raw = f.read_text(encoding="utf8", errors="replace")
    if issues is not None and raw and not raw.endswith("\n"):
        issues.add(f.name)
    for l in raw.splitlines():
        try:
            out.append(json.loads(l))
        except ValueError:
            if issues is not None:
                issues.add(f.name)
    return out


def credential():
    token = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not token:
        raise RuntimeError("Set DEEPSEEK_API_KEY in the local worker environment")
    return token


def profile(d, gate):
    template = ROOT / "profile"
    cfg = d / "dsh-home/profiles/ego"
    cfg.mkdir(parents=True)
    (d / "workspace").mkdir()
    bundles = [
        "@deepseek-ai/dsh-base",
        "@deepseek-ai/dsh-headless",
        "@steward/dsh-bundle-doro",
        "@steward/dsh-bundle-rgbd-video-gen",
        "@steward/dsh-bundle-novelanything",
    ]
    deps = {}
    for module in bundles[2:]:
        path = SRC / "dsh/packages" / module.split("/")[1]
        dest = cfg / "node_modules" / module
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.symlink_to(path, target_is_directory=True)
        deps[module] = "link:" + str(path)
    save(
        cfg / "package.json",
        dict(
            name="dsh-profile-ego", private=True, dependencies=deps, dsh=dict(profile=dict(bundles=bundles))
        ),
    )
    for fn in ("cordis.yml", "cordis.patch.yml"):
        shutil.copyfile(template / fn, cfg / fn)
    (d / "dsh-home/cordis.patch.yml").write_text(
        "- id: agent-default-model\n  config: {provider: deepseek-official, model: deepseek-flash, reasoningEffort: low}\n- id: session-title-llm\n  disabled: true\n"
    )
    tools = (
        (template / "tools.yml")
        .read_text()
        .replace(
            "endpoint: 'http://127.0.0.1:20723'",
            f"endpoint: 'http://127.0.0.1:{gate}'\n    timeoutMs: 220000",
        )
    )
    if f"http://127.0.0.1:{gate}'" not in tools:
        raise ValueError("Expected a local endpoint in profile/tools.yml")
    (d / "tools.yml").write_text(tools)


def native_rules(version):
    """Load the exact bytes already pinned in the revision. No Python import of a candidate."""
    from core96 import MeasuredRules, NAME
    from baseline96 import load_baseline, policysha
    raw = (Path(os.environ["RSI_REV"]) / NAME).read_bytes()
    frozen = load_baseline()
    if (hashlib.sha256(raw).hexdigest() != version["files"][NAME]
            or policysha(frozen) != version["sources"]["selected_baseline"]):
        raise ValueError("Revision changed after policy snapshot")
    return MeasuredRules(frozen["core"], raw.decode("utf-8"))


def bind_lite_revision(runtime):
    """Use the same AST-selected, sandbox-executed helpers as Bridge, including source reuse."""
    if not runtime.control().get("pointSegmentation"):
        raise RuntimeError("Lite RSI requires configured optional ego_locate")
    run, manage = runtime.cells.run, runtime.hooks.manage
    runtime.cells.run = lambda req: run(Bridge.with_shared(runtime, req, "helpers.py"))
    runtime.hooks.manage = lambda req: manage(Bridge.with_shared(runtime, req, "guards.py"))


def explorer_launch(instruction, guidance, version, *, record=None):
    """Resolve both the launch text and tool declarations from the same pinned snapshot."""
    engine = engine_name()
    filename = "legacy.txt" if engine == "universal_lite" and version["legacySkills"] else "prompt.txt"
    template = (ROOT / PROMPTS[engine] / filename).read_text(encoding="utf8")
    tools = None
    if version.get("researchMode"):
        from research_policy import EXPLORER_PROMPT, TOOL_CONFIG, decode
        from research_tool_schema import validate_tools
        raw = (Path(os.environ["RSI_REV"]) / "robot.json").read_bytes()
        if (engine != "universal_lite" or version["legacySkills"] or not version.get("bidirectional")
                or hashlib.sha256(raw).hexdigest() != version["files"]["robot.json"]
                or hashlib.sha256(guidance.encode()).hexdigest() != version["files"]["guidance.txt"]):
            raise ValueError("Changed robot declaration or Explorer guidance")
        changes = decode(raw.decode())
        template = changes.get(EXPLORER_PROMPT, template)
        if TOOL_CONFIG in changes:
            tools = validate_tools(changes[TOOL_CONFIG])
    def render(text):
        return lite_policy.render(text, template, guidance, bidirectional=version.get("bidirectional"))
    prompt = render(instruction)
    if pinned := version.get("sources", {}).get("world_icl"):
        overlay, evidence = memory_context(version["benchmark"], instruction, pinned)
        if record is not None:
            record.update(evidence)
        if overlay:
            prompt += "\n\n" + overlay
    return prompt, hashlib.sha256(render("<operator task>").encode()).hexdigest(), tools


def launch_agent(d, gate, instruction, guidance, version):
    evidence = {}
    prompt, template_hash, tools = explorer_launch(instruction, guidance, version, record=evidence)
    if evidence:
        save(d / "world-icl.json", evidence)
    profile(d, gate)
    (d / "task.txt").write_bytes(prompt.encode())
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in (
            "HOME",
            "LANG",
            "LC_ALL",
            "PATH",
            "NODE_PATH",
            "TMPDIR",
            "SSL_CERT_FILE",
            "NODE_EXTRA_CA_CERTS",
            "STEWARD_LITE_LEGACY_SKILLS",
            "DEEPSEEK_BASE_URL",
            "STEWARD_ASSEMBLY_PROFILE",
            "STEWARD_RUNTIME_PLUGINS",
            "STEWARD_PYTHON_BELIEF_MODE",
            "STEWARD_RGBD_ESTIMATOR",
            "STEWARD_SOURCE",
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
        )
    }
    env["STEWARD_EGO_ENGINE"] = engine_name()
    if tools is not None:
        env["STEWARD_RESEARCH_TOOLS_JSON"] = json.dumps(tools)
    if version.get("nativeCore"):
        env["RSI_NATIVE_CORE"] = "1"
    env.update(DSH_HOME=str(d / "dsh-home"), DEEPSEEK_API_KEY=credential())
    now = time.time()
    save(
        d / "start.json",
        dict(
            start=now,
            deadline=now + T,
            model="deepseek-flash",
            effort="low",
            fresh_session=True,
            prompt=hashlib.sha256(prompt.encode()).hexdigest(),
            templateSha256=template_hash,
            **version,
        ),
    )
    with (d / "actor.stderr").open("wb") as err:
        p = subprocess.Popen(
            [
                str(SRC / "dsh/node_modules/.bin/dsh"),
                "--profile",
                "ego",
                "--patch",
                str(d / "tools.yml"),
                "--json",
                prompt,
            ],
            cwd=d / "workspace",
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=err,
            env=env,
            start_new_session=True,
        )
    (d / "actor.pid").write_text(str(p.pid))

    def reader():
        with (d / "actor.jsonl").open("w", encoding="utf8", buffering=1) as stream:
            for buf in p.stdout:
                try:
                    r = json.loads(buf)
                except ValueError:
                    continue
                if r.get("type") not in ("session", "tool_call", "tool_result", "final", "error"):
                    continue
                r["wall"] = time.time()
                stream.write(json.dumps(r, ensure_ascii=False) + "\n")

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    return p, t, now


def progress(ev):
    return {
        "steps": ev.get("steps", ev.get("take_action_cnt", 0)),
        "limit": ev.get("horizon_steps", ev.get("step_lim")),
    }


def precheck(d, port, device, group):
    from smoke import verify

    probe = d / "probe"
    probe.mkdir()
    shutil.copyfile(d / "services.toml", probe / "services.toml")
    test = Bridge(probe, port, group)
    try:
        verify(test)
    finally:
        test.hooks.close()
    if not npu_records(d, device, group):
        raise ValueError("No NPU precheck evidence")


def motion_evidence(d, engine):
    issues = set()
    stats = motion_stats(d, issues, {"engine": engine})
    stats["partial_log"] = bool(issues)
    return stats


def evidence(d, events, status, score, valid, *, engine="bridge", issues=None):
    issues = set() if issues is None else issues
    details = motion_evidence(d, engine)
    details.update(completion_flags(events, status, score, valid, issues))
    details["partial_log"] |= bool(issues)
    # DSH can reject the input before emitting a tool event on any engine.
    errors = [e for e in events if e["type"] == "error"]
    invalid_json = any("tool input is invalid json" in json.dumps(e).lower() for e in errors)
    if status == "dsh_crash" and (d / "actor.stderr").is_file():
        with (d / "actor.stderr").open("rb") as stream:
            invalid_json = invalid_json or any(
                b"tool input is invalid json" in line.lower() for line in stream
            )
    if engine != "bridge":
        return dict(details, invalid_tool_json=invalid_json)
    calls = [e for e in events if e["type"] == "tool_call"]
    faults = collections.Counter(r.get("event") for r in rows(d / "hooks.jsonl"))
    extra = dict(
        **details,
        tool_counts=collections.Counter(e["tool"] for e in calls if e.get("tool")),
        actor_errors=len(errors),
        invalid_tool_json=invalid_json,
        tool_errors=sum(
            e.get("status") in ("error", "failed") for e in events if e["type"] == "tool_result"
        ),
        hook_faults=faults["runtime_fault"],
        hook_validation_errors=faults["validation_failed"],
    )
    save(d / "outcome-evidence.json", extra)
    return extra


def episode(g, i, device, p, tag):
    engine = engine_name()
    bridge = engine == "bridge"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError("Invalid run tag")
    d = ROOT / "runs" / tag
    d.mkdir(parents=True, exist_ok=False)
    sam = ROOT / "sam" / str(device)
    save(
        d / "run.json",
        dict(group=g, index=i, engine=engine, npu=device, port=p, startup=time.time(), pid=os.getpid()),
    )
    status = "startup_error"
    sim = actor = app = b = reader = None
    now = None
    err = None
    hookstats = {}
    model_rc = None
    version = {}
    native = None
    isolated = None
    isolated_state = {}
    selector = {}
    instruction = None
    pre = 0
    path = d / "port/eval.json"
    try:
        guidance, version = policy(g)
        save(d / "policy.json", version)
        shutil.copyfile(sam / "services.toml", d / "services.toml")
        from rsi_worker import port_pair
        requested = p
        p = port_pair(p, device if os.getenv("RSI_MANAGED_LANE") == "1" else None)
        if p != requested:
            print("port pair changed", requested, p, flush=True)
            save(d / "run.json", dict(read(d / "run.json"), requested_port=requested, port=p))
        credential()
        sim = start(d, g, i, device, p)
        selector = read(d / "selector.json")
        if selector["renderer"] not in ("npu_tex", "t4"):
            raise ValueError("This experiment requires audited T2 or T4 rendering")
        ident = ready(d, sim, p)
        save(d / "identity.json", ident)
        if selector["body"] != ident.get("embodiment"):
            raise ValueError("Identity differs from selected body")
        ev = read(path)
        instruction = ev.get("lang") or ev.get("instruction")
        if not instruction and selector.get("split") == "validation":
            instruction = selector.get("task")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Missing public task instruction")
        print("ready", g, i, instruction, progress(ev), flush=True)
        if bridge:
            precheck(d, p, device, g)
            b = Bridge(d, p, g)
            app = ThreadingHTTPServer(("127.0.0.1", p + 1), Handler)
            app.agent = b
            threading.Thread(target=app.serve_forever, daemon=True).start()
        elif version.get("researchMode"):
            from research_runtime import IsolatedRobot
            initial = progress(ev)
            isolated = IsolatedRobot(d, p, device, ident["embodiment"], version).start(
                dict(remainingSeconds=T, physicsSteps=initial["steps"], horizonSteps=initial["limit"]))
            b = isolated
            save(d / "initial.json", dict(engine=engine, isolated=True))
        else:
            from steward.cli import _start_ego
            from steward.ego.segmenter import Segmenter

            segmenter = Segmenter.from_files(SRC / "config/segmentation.toml", d / "services.toml")
            b, app = _start_ego(
                f"http://127.0.0.1:{p}", p + 1, d, segmenter=segmenter, body=ident["embodiment"]
            )
            if b.control().get("engine") != engine:
                raise RuntimeError("Engine mismatch between Ego and DSH")
            if version.get("bidirectional"):
                bind_lite_revision(b)
                if version.get("nativeCore"):
                    native = b.core_rules = native_rules(version)
                b.omit_recent_programs = "recent" in lite_policy.split_guidance(guidance)[0]

            save(
                d / "initial.json",
                dict(objects=len(b.objects), error=b.last_error, seg=b.segmentation, engine=b.engine_name),
            )
        ev2 = read(path)
        if progress(ev2) != progress(ev) or ev2.get("success") is not False:
            raise ValueError("Precheck changed robot progress or lacked an unscored start")
        save(d / "steps.json", progress(ev2))
        if not bridge:
            def trial_clock():
                progress_now = read(d / "steps.json")
                return dict(remainingSeconds=max(0, int(now + T - time.time())) if now else T,
                            physicsSteps=progress_now["steps"], horizonSteps=progress_now["limit"])
            b.trial_clock = trial_clock
        pre = len(npu_records(d, device, g))
        save(
            d / "service-start.json",
            dict(wall=time.time(), prior=len(rows(sam / "requests.jsonl")), npu_precheck=pre),
        )
        # Check liveness after launch_agent returns, before the first Ego action is relayed.
        launch = isolated.explorer.launching(lambda: actor.poll() is None) if isolated is not None else nullcontext()
        with launch:
            actor, reader, now = launch_agent(d, p + 1, instruction, guidance, version)
        print("deepseek launched", actor.pid, now, flush=True)
        last = None
        while True:
            try:
                ev = read(path)
            except (FileNotFoundError, ValueError):
                ev = {}
            if ev:
                upd = progress(ev)
                if upd != last:
                    save(d / "steps.json", upd)
                    with (d / "score-progress.jsonl").open("a") as s:
                        s.write(json.dumps(dict(wall=time.time(), **upd, success=ev.get("success"))) + "\n")
                    last = upd
            model_rc = actor.poll()
            status = _classify_port_end(
                stopped=(d / "stop").exists(),
                timed_out=time.time() >= now + T,
                ev=ev,
                dsh_rc=model_rc if not (b if bridge else b.binding).busy() else None,
                port_rc=sim.poll(),
                ego_rc=None,
            )
            if status is not None:
                break
            time.sleep(0.12)
    except Exception as ex:
        if isolated is not None:
            isolated.finish()
        err = type(ex).__name__ + ": " + str(ex)[:320]
        traceback.print_exc()
        status = "runtime_error" if now else "startup_error"
    finally:
        end = time.time()
        if isolated is not None:
            isolated.finish()
        try:
            try:
                save(d / "terminal.json", dict(reason=status, wall=end, error=err))
            finally:
                if b is not None and isolated is None:
                    (b.stop if bridge else b._stop_event).set()
                stop(actor)
                if reader:
                    reader.join(3)
        finally:
            try:
                if isolated is not None:
                    b = None
                    try:
                        isolated_state = isolated.close()
                        hookstats = isolated_state["hooks"]
                    except Exception as ex:
                        err = err or str(ex)[:320]
                        traceback.print_exc()
                if app:
                    if bridge:
                        app.shutdown()
                        app.server_close()
                    else:
                        app.stop()
                if b is not None:
                    if bridge and b.busy():
                        b.worker.join(30)
                    if not bridge and b._worker_thread:
                        b._worker_thread.join(12)
                    hookstats = b.hooks.status().get("stats", {})
                    if bridge:
                        b.hooks.close()
                    else:
                        b.stop()
                        save(
                            d / "last.json",
                            dict(
                                objects=len(b.objects), seg=b.segmentation, corrections=b.corrections.snapshot()
                            ),
                        )
            finally:
                stop(sim)
    last_ev = {}
    launch_receipt = {}
    nf = 0
    if now is not None:
        try:
            last_ev = read(path)
            nf = len(npu_records(d, device, g)) - pre
            if nf <= 0:
                raise ValueError("No post-precheck NPU evidence")
            if policy(g)[1] != version:
                raise ValueError("Policy or source changed during run")
            if version.get("researchMode") or version.get("sources", {}).get("world_icl"):
                startup = read(d / "start.json")
                memory_record = {}
                text, template_hash, _ = explorer_launch(instruction, guidance, version, record=memory_record)
                if memory_record and read(d / "world-icl.json") != memory_record:
                    raise ValueError("World-ICL retrieval changed after launch")
                digest = hashlib.sha256(text.encode()).hexdigest()
                if ((d / "task.txt").read_bytes() != text.encode() or startup.get("prompt") != digest
                        or startup.get("templateSha256") != template_hash
                        or startup.get("policySha256") != version["policySha256"]):
                    raise ValueError("Explorer startup instructions do not match the pinned policy")
                launch_receipt.update(promptSha256=digest, templateSha256=template_hash)
            if type(last_ev.get("success")) is not bool or last_ev.get("infra_error"):
                raise ValueError("Invalid final port score")
        except (OSError, ValueError, TypeError) as exc:
            err = err or str(exc)[:320]
    actor_issues = set()
    events = rows(d / "actor.jsonl", actor_issues)
    calls = [e for e in events if e["type"] == "tool_call"]
    cells = rows(d / "cells.jsonl")
    sams = sum(bool(c.get("sam") and c.get("ok")) for c in cells)
    valid = bool(now is not None and not err and status not in INFRA_END_REASONS and calls and nf > 0)
    if valid and last_ev.get("success") is True:
        status = "success"
    compliant = sams > 0 and all(hookstats.get(h, 0) > 0 for h in ("on_estimate", "on_plan", "on_motion"))
    details = evidence(d, events, status, last_ev.get("success"), valid, engine=engine, issues=actor_issues)
    if not valid:
        category = "invalid_tool_json" if details["invalid_tool_json"] and status == "dsh_crash" else status
        if status in ("agent_done", "success", "horizon_done", "timeout"):
            category = "incomplete_evidence"
    elif last_ev["success"] and not compliant:
        category = "missing_protocol"
    elif details["false_completion"]:
        category = "false_completion"
    elif details["agent_done_without_success"]:
        category = "agent_done_without_success"
    else:
        category = status
    report = dict(
        **launch_receipt,
        group=g,
        index=i,
        engine=engine,
        task=selector.get("task"),
        instructionSha256=instruction_hash(instruction) if isinstance(instruction, str) else None,
        device=device,
        host=socket.gethostname(),
        reason=status,
        error=err,
        category=category,
        official_success=last_ev.get("success"),
        success=(last_ev.get("success") is True and valid and compliant),
        protocol_ok=compliant,
        infra_error=not valid,
        seconds=round(end - now, 1) if now else 0,
        **progress(last_ev),
        model_rc=model_rc,
        tools=len(calls),
        cells=len(cells),
        sam_cells=sams,
        locate_calls=sum(e.get("tool") == "ego_locate" for e in calls),
        location_results=len(rows(d / "locations.jsonl")),
        cells_ok=sum(bool(c.get("ok")) for c in cells),
        actual_seed=last_ev.get("seed"),
        npu_frames=nf,
        hooks=hookstats,
        world_icl=version.get("sources", {}).get("world_icl"),
        policySha256=version.get("policySha256"),
        policy_revision=version.get("revision"),
        **details,
    )
    for name in (
        "scenario",
        "benchmark",
        "params",
        "body",
        "fixed",
        "split",
        "splitVersion",
        "manifestSha256",
        "trainSha256",
        "caseSha256",
        "selection",
        "renderer",
        "revision",
    ):
        if name in selector:
            report[name] = selector[name]
    if native is not None:
        report["native_core"] = native.summary()
    if isolated is not None:
        report["prelaunch_rejected"] = isolated.explorer.rejected
    if isolated_state:
        report["native_core"] = isolated_state["native"]
        report["source_hits"] = isolated_state["source_hits"]
        report["source_lines"] = isolated_state.get("source_lines",{})
    # Capture after DSH has closed its session. Archiving must not alter the independent score.
    if calls:
        from research_evidence import archive_clocks
        try:
            report["tool_clocks"] = archive_clocks(d, cells)
        except (OSError, ValueError, TypeError):
            report["tool_clocks"] = dict(incomplete=True)
    save(d / "result.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("robotwin", "libero", "robocasa"))
    parser.add_argument("index", type=int)
    parser.add_argument("card", type=int)
    parser.add_argument("port", type=int, help="Loopback port. The controller also uses port + 1.")
    parser.add_argument("tag", help="Fresh directory under runs/")
    args = parser.parse_args()
    if args.index < 0 or args.card < 0 or not 1024 <= args.port <= 65534:
        parser.error("Expected nonnegative index and device, and ports in 1024..65535")
    result = episode(args.group, args.index, args.card, args.port, args.tag)
    return int(result["infra_error"])


if __name__ == "__main__":
    raise SystemExit(main())
