"""Fork the same sealed inputs for two independent Codex threads. Join under scratch/ only."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy
import json
import os
import time

import jsonschema

import evolver_codex as client
from link96 import save
import native_tree as box
from native_research import SCOPE, action, instructions, reply, tools
from native_resident import valid

MAX_RETURN = 8 * 1024 * 1024


def deliver(store, before, after, label):
    """No Git metadata, executable hooks or automatic candidate edits cross the join."""
    prefix = "scratch/helpers/" + label + "/"
    original, final = store.restore(before), store.restore(after)
    data, removed = {}, []
    for path in sorted(set(original) | set(final)):
        if path.startswith((".git/", ".branches/", "evidence/", "scratch/helpers/")):
            continue
        if original.get(path) == final.get(path):
            continue
        if path not in final:
            removed.append(path)
        else:
            data[prefix + "files/" + path] = (0, final[path][1])
    files = [key.removeprefix(prefix + "files/") for key in data]
    if sum(len(value) for _, value in data.values()) > MAX_RETURN or len(files) > 128:
        raise ValueError("Helper delivery too large")
    data[prefix + "changes.json"] = (0, box.packed(dict(files=files, removed=removed)))
    box.check(data)
    return data, dict(directory=prefix, files=files, removed=removed)


def _work(repo, spec, phase, label, task, allowance, call):
    entry = repo.root / "helper.json"
    info = dict(phase=phase, before=repo.head, task=task, label=label, call=call, start=time.time(),
                allowance=allowance, image=spec["image"])
    save(entry, info)
    repo.last = box.digest(info)
    log = []
    choices = tools(spec, child=True)
    agent = None

    def run(name, args, call_id):
        command = args["cmd"]
        request = valid(args) if name == "lab_process" else None
        i = repo.count
        key = f"{label}-{i}"
        save(repo.root / f"{i:05d}.intent", dict(tool=name, args=args, id=call_id, before=repo.head))
        op = "lab_process" if request else "exec_command"
        row = dict(key=key, op=op, phase=phase)
        result = repo.command(command, row, label, request=request)
        log.append(row)
        save(repo.root / "log.json", log)
        result["stdout"] = result["stdout"][:100000]
        return reply(box.packed(result).decode(), ok=result["code"] == 0)

    def dispatch(name, args, call_id):
        selected = next((x for x in choices if x["name"] == name), None)
        if not selected or not jsonschema.Draft202012Validator(selected["inputSchema"]).is_valid(args):
            return reply("A helper has only a private shell and job manager", False)
        if repo.count >= allowance - 1:
            return reply("Stop tool use. Report the work completed so far.", False)
        if name == "lab_process":
            try:
                valid(args)
            except ValueError as exc:
                return reply(str(exc), False)
        return run(name, args, call_id)

    try:
        agent = client.Codex(spec["model"], choices)
        info.update(thread=agent.thread, ready=time.time())
        save(entry, info)
        prompt = SCOPE + instructions(spec) + (
            "\nIsolated parallel helper. Phase " + phase + ". You have your own copy of /work. "
            "Never submit or schedule. Only shell and process tools are available. "
            "Write changes to regular files in your main checkout. The parent will review the "
            "changed files under scratch/helpers/. Avoid modifying existing scratch files unless necessary. "
            "Keep test services local. Finish with a concise report.\n" + task)
        report = agent.turn(prompt, dispatch, timeout=int(os.getenv("RSI_NATIVE_TIMEOUT_S", "1800")))
        if repo.session:
            final = run("lab_process", dict(op="checkpoint", cmd="", name=""), "controller")
            if not final["success"]:
                raise ValueError("Helper checkpoint failed")
        data, delivery = deliver(repo.store, info["before"], repo.head, label)
        result = dict(label=label, ok=True, report=report[:16000], **delivery)
    except Exception as exc:
        # Partial changes remain in that helper's journal, never in a candidate.
        data = {}
        result = dict(label=label, ok=False, reason=type(exc).__name__)
    finally:
        repo.close()
        if agent:
            agent.close()
    save(entry, dict(info, end=time.time(), result=result, after=repo.head, count=repo.count))
    return data, result


def parallel(lab, tasks, call):
    if not lab.repo.resident or not lab.spec["helpers"] or lab.helpers or len(tasks) != 2:
        return reply("Two available helper slots and resident mode are required", False)
    if any(not task.strip() or len(task) > 24000 for task in tasks):
        return reply("Expected two bounded tasks", False)
    # Reserve two checkpoints and the join. Both helpers spend the same phase budget.
    allowance = (lab.remaining() - 3) // 2
    if allowance < 2:
        return reply("Insufficient investigation budget for two helpers", False)
    lab.checkpoint()
    lab.helpers = 2
    start = lab.repo.head
    tickets = []
    for index in (1, 2):
        label = f"pair-{lab.sequence}-{index}"
        fork = copy(lab.repo)
        fork.root = lab.repo.root / label
        fork.root.mkdir(mode=0o700, exist_ok=False)
        fork.session, fork.count = None, 0
        tickets.append((fork, lab.spec, lab.phase, label, tasks[index-1], allowance, call))
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="evolver") as pool:
        futures = [pool.submit(_work, *ticket) for ticket in tickets]
        outcomes = [future.result() for future in futures]
    if lab.repo.head != start:
        raise client.AgentError("Concurrent change outside isolated helpers")
    incoming = {k: v for data, _ in outcomes for k, v in data.items()}
    reports = [result for _, result in outcomes]
    if incoming:
        try:
            lab.checkpoint(incoming=lab.repo.store.freeze(incoming))
        except ValueError:
            return reply("Helper writes not imported. Review helper receipts and retry on a clean head.", False)
    summary = json.dumps(reports, ensure_ascii=False)
    lab._batch(action("spawn_agent", text=summary), finding="Two independent worktrees", call=call)
    return reply(summary, ok=any(r["ok"] for r in reports))
