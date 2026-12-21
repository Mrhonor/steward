"""Linux worker routing and validated job identifiers shared by the lane and RPC."""

import os
from pathlib import Path
import re

if not __debug__:
    raise RuntimeError("RSI integrity checks require Python without -O")

ROLES = {"robotwin": ("robotwin",), "kitchen": ("libero", "robocasa")}
JOB = re.compile(r"(h-)?(b|r[0-9]{2})-(libero|robocasa|robotwin)-([0-9]+)(-repeat)?(-try[23])?")


def groups():
    role = os.getenv("RSI_WORKER_ROLE")
    if role not in ROLES:
        raise ValueError("Configure RSI_WORKER_ROLE=robotwin or kitchen")
    return ROLES[role]


def cards():
    raw = os.getenv("SAM_CARDS", "").split(",")
    if any(not re.fullmatch("[0-9]+", item.strip()) for item in raw):
        raise ValueError("Configure SAM_CARDS as comma-separated integer device IDs")
    allowed = [int(item) for item in raw]
    if len(set(allowed)) != len(allowed):
        raise ValueError("Duplicate SAM device")
    return allowed


def validate(job, revision):
    tag = job["tag"]
    match = JOB.fullmatch(tag)
    if not match or len(tag) > 120:
        raise ValueError("Invalid RSI job tag")
    expected = "base" if match[2] == "b" else match[2]
    if expected != revision or revision != job["revision"]:
        raise ValueError("Mismatched RSI revision")
    if job["g"] not in groups() or job["g"] != match[3]:
        raise ValueError("Mismatched worker role or task")
    if type(job["i"]) is not int or job["i"] != int(match[4]):
        raise ValueError("Mismatched task index")
    if "case" in job and (job["case"]["benchmark"], job["case"]["index"]) != (job["g"], job["i"]):
        raise ValueError("Mismatched task selector")


def initialize():
    groups()
    for name in ("queue", "active", "done", "runs", "revisions"):
        Path(name).mkdir(exist_ok=True)


def pending():
    # Jobs move from queue to active by atomic rename while snapshots are produced.
    tags = set()
    for name in ("queue", "active"):
        for path in Path(name).glob("*.json"):
            parts = path.stem.split("-", 2)
            if len(parts) != 3 or not JOB.fullmatch(parts[-1]):
                raise ValueError("Unexpected queue entry")
            tags.add(parts[-1])
    return tags
