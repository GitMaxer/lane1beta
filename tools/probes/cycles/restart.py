"""Private run state for a trusted local CPU experiment, separate from model checkpoints."""
from __future__ import annotations

import json

import torch

from tools.probes.swr.run import Snapshot, owner
from ziwago.organism.trainer_handoff import data_sha256


def save_night(directory, index, runtime, memory, past, prefix):
    """The log already contains the last carry receipt. Never overwrite an earlier night."""
    snapshot = Snapshot(runtime)
    payload = dict(core=snapshot.core, outer=snapshot.outer, items=memory.items,
                   past=past, log=prefix, nights=index)
    path = directory / f"night-{index:02}.snapshot"
    with path.open("xb") as f:
        torch.save(dict(payload=payload, digest=data_sha256(payload)), f)


def read_night(path, header):
    with path.open("rb") as f:
        archive = torch.load(f, map_location="cpu", weights_only=True)
    data = archive["payload"]
    if data_sha256(data) != archive["digest"]:
        raise ValueError("invalid run state")
    records = [json.loads(line) for line in data["log"].splitlines()]
    if (not records or records[0]["stage"] != "start" or records[-1]["stage"] != "carry"
            or any(records[0].get(k) != v for k, v in header.items())
            or not 1 <= data["nights"] <= len(header["order"])
            or [r["family"] for r in records if r["stage"] == "lesson"]
            != list(header["order"][:data["nights"]])
            or sum(r["stage"] == "carry" for r in records) != data["nights"]):
        raise ValueError("snapshot does not match the requested run")
    return data, records[-1]


def restore_night(path, header, runtime, memory, output):
    data, carry = read_night(path, header)
    runtime.core_organism.load_runtime_state(data["core"], remove_missing_attributes=True)
    runtime.load_v19_state(data["outer"])
    memory.items = data["items"]
    if owner(runtime) != carry["owner"] or memory.snapshot()[1] != carry["trace"]:
        raise RuntimeError("restored owner or memory differs from the last wake")
    output.write(data["log"])
    output.flush()
    return data["nights"], data["past"], carry
