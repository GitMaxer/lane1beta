"""Literal qualification and status-only native CA3 read. No labels or partner lookup."""
import hashlib

import numpy as np
import torch

from evidence import span
from proposal import Registry
from prompts import axis, parse, unit


def sha(a):
    return hashlib.sha256(np.asarray(a, dtype="<f4").tobytes()).hexdigest()


def allowed(bank, prompt, clause):
    reg = Registry()
    raw = prompt.encode()
    sid = "query."+hashlib.sha256(raw).hexdigest()
    a = span(reg, raw, sid, clause.person, clause.role, clause.start, clause.end)
    b = span(reg, raw, sid, clause.place, "context", clause.start, clause.end)
    status, permit = bank.qualify(reg, a, b, "partner")
    if permit is None:
        return status
    try:
        if not (bank.current(permit, reg, a, b, "partner") and not permit.authority
                and not permit.execution_permitted and permit.slot == (a.key, b.identity, "partner")):
            raise RuntimeError("stale or invalid source qualification")
        return status
    finally:
        bank.release(permit)


def direction(core, prompt, bank, encode, *, training):
    result, info = [], []
    ro = core.dendritic_plateau_readout
    for clause in parse(prompt):
        fact = clause.role not in ("silence", "copy")
        status = allowed(bank, prompt, clause) if fact else clause.role
        witness = dict(slot=clause.key, span=[clause.start, clause.end], status=status)
        info.append(witness)
        if fact and status != "QUALIFIED":
            result.append(None)
            continue
        a = axis(clause, encode)
        witness["source"] = sha(a)
        if fact and not training:
            idx, similarity = ro.resolve_episode_pole(torch.tensor(a, dtype=torch.float32))
            state = ro.episode_trace_status(idx) if idx is not None else "missing"
            witness.update(row=idx, resonance=float(similarity), trace=state)
            if idx is None or similarity < .99999 or state != "unique":
                result.append(None)
                continue
            # Only the actual cue pole. Never consume episode trace token IDs.
            a = unit(ro.w_ca3_attractors[idx].detach().cpu().double().numpy())
        result.append(a)
        witness["direction"] = sha(a)
    return result, info
