"""Research-only delayed projector credit on admitted single-content TRAIN pairs.

Local physiological credit executes in native order. Only W is held until the
terminal window has actually completed. A silent terminal flushes witnessed
content credit alone; there is never a fabricated terminal gradient.
"""
from __future__ import annotations

import math
import torch

from .cam_paired_terminal_credit import terminal_floor

MODES = ("projector_deferred", "projector_deferred_guard")
TOL = 2e-6


def _gaps(W, x, target):
    z = x @ W
    return z[target] - z[torch.arange(z.numel()) != target]


def joint_step(W, events, *, eos, history=(), guarded=False):
    """Return one bounded update and receipt; events=(feature,error,gain,target).

    Project the summed actual proposals onto the first content/EOS and actual
    terminal worst-rival halfspaces (12 cyclic passes, deterministic order).
    Then cap against every historical/current terminal rival and recheck
    rounded FP32 weights. No feasibility or language-quality claim.
    """
    if (W.ndim != 2 or W.dtype != torch.float32 or W.device.type != "cpu"
            or W.numel() > 1_000_000 or not torch.isfinite(W).all()
            or type(eos) is not int or not 0 <= eos < W.shape[1]
            or len(events) > 2 or len(history) > 128
            or type(guarded) is not bool):
        raise ValueError("Invalid bounded transactional projector")
    for x, e, g, y in events:
        if (x.shape != (W.shape[0],) or e.shape != (W.shape[1],)
                or x.dtype != W.dtype or e.dtype != W.dtype
                or x.device != W.device or e.device != W.device
                or not torch.isfinite(x).all() or not torch.isfinite(e).all()
                or not math.isfinite(g) or not 0 < g <= 2.5
                or type(y) is not int or not 0 <= y < W.shape[1]):
            raise ValueError("Invalid native event")
    if len(events) == 2 and (events[0][3] == eos or events[1][3] != eos):
        raise ValueError("Invalid content/terminal event order")
    if any(v.shape != (W.shape[0],) or v.dtype != W.dtype or v.device != W.device
           or not torch.isfinite(v).all() or not math.isfinite(f) or f <= 0
           for v, f in history):
        raise ValueError("Invalid terminal floor")
    first = events[0] if events and events[0][3] != eos else None
    terminal = events[-1] if events and events[-1][3] == eos else None
    D = torch.zeros_like(W, dtype=torch.float64)
    budget = 0.
    for x, e, g, _ in events:
        part = torch.outer(x, e).double() * g
        D += part
        budget += float(part.norm())
    raw_norm = float(D.norm())
    if not math.isfinite(raw_norm) or not math.isfinite(budget):
        raise ValueError("Nonfinite native proposals")
    normals = []
    first_before = None
    terminal_before = None
    if first is not None:
        x, _, _, y = first
        z = x @ W
        first_before = float(z[y] - z[eos])
        A = torch.zeros_like(D); A[:, y] = x; A[:, eos] = -x
        normals.append(A)
    if terminal is not None:
        x = terminal[0]
        z = x @ W
        # The worst rival is selected from the actual pair-start read.
        rival = max((i for i in range(len(z)) if i != eos), key=lambda i: float(z[i]))
        terminal_before = float(z[eos] - z[rival])
        A = torch.zeros_like(D); A[:, eos] = x; A[:, rival] = -x
        normals.append(A)
    coefficients = []
    if guarded:
        for _ in range(12):
            for A in normals:
                norm2 = float(A.square().sum())
                a = max(0., -float((A * D).sum()) / norm2) if norm2 else 0.
                D += a * A
                coefficients.append(a)
    direction = D.float()
    projected_norm = float(direction.double().norm())
    if not math.isfinite(projected_norm) or projected_norm > budget + TOL:
        raise RuntimeError("Transactional norm exceeded sum of witnessed proposals")
    scale = 1.
    checks = list(history) if guarded else []
    if guarded and terminal is not None:
        checks.append((terminal[0], terminal_before))
    if checks:
        X = torch.stack([x for x, _ in checks]).double()
        F = torch.tensor([f for _, f in checks], dtype=torch.float64)
        z = X @ W.double(); d = X @ direction.double()
        mask = torch.arange(W.shape[1]) != eos
        gap = z[:, eos, None] - z[:, mask]
        change = d[:, eos, None] - d[:, mask]
        # The previous rounded FP32 check is authoritative. FP64 affine
        # evaluation can differ by a few ulps at an already tight floor;
        # clamp its slack rather than rejecting an otherwise valid owner.
        if any(float(_gaps(W,v,eos).min()) < floor-TOL for v,floor in history):
            raise RuntimeError("Terminal floor lost before transactional commit")
        negative = change < 0
        # The authoritative rounded check below still guards all rivals.
        if bool(negative.any()):
            slack = (gap - F[:, None] + TOL*.25).clamp_min(0.)
            scale = min(1., float((slack[negative] / -change[negative]).min()))
    nominal = scale
    for attempt in range(14):
        C = W.clone()
        C.add_(direction, alpha=scale)
        first_after = None
        if first is not None:
            z = first[0] @ C
            first_after = float(z[first[3]] - z[eos])
        terminal_after = None if terminal is None else float(_gaps(C, terminal[0], eos).min())
        min_slack = min((float(_gaps(C, v, eos).min())-floor for v, floor in history), default=None)
        applied = float((C.double() - W.double()).norm())
        if (torch.isfinite(C).all() and applied <= budget + TOL
                and (not guarded or ((min_slack is None or min_slack >= -TOL)
                    and (first_before is None or first_after >= first_before - TOL)
                    and (terminal_before is None or terminal_after >= terminal_before - TOL)))):
            break
        if not guarded:
            raise RuntimeError("Invalid unguarded transaction")
        scale = scale*.5 if attempt < 12 else 0.
    else:
        raise RuntimeError("Rounded transaction could not preserve floors")
    return C, dict(native_norm_budget=budget, summed_norm=raw_norm,
        projected_norm=projected_norm, projection_coefficients=coefficients,
        nominal_scale=nominal, scale=scale, backtracks=attempt,
        requested_update_norm=projected_norm*scale, applied_delta_norm=applied,
        first_gap_before=first_before, first_gap_after=first_after,
        current_eos_before=terminal_before, current_eos_after=terminal_after,
        min_floor_slack=min_slack, write_nonzero=bool(torch.count_nonzero(C-W)))


def stage_event(s, loop, row, x, e, gain):
    """Record actual native local proposal without changing W."""
    from ziwago.organism.trainer_handoff import data_sha256
    W = loop.w_projector
    target = loop.token_to_col[row["target_token_id"]]
    if (not torch.isfinite(x).all() or not torch.isfinite(e).all()
            or not math.isfinite(gain) or not 0 < gain <= 2.5):
        raise ValueError("Invalid witnessed native proposal")
    before = data_sha256(W)
    row["projector_credit"] = dict(feature=x.cpu().tolist(), error=e.cpu().tolist(),
        requested_gain=gain, before_sha256=before, after_sha256=before,
        staged=True, applied_delta_norm=0.)
    return 0., 0.


def finish_event(s, loop, row, update):
    """Settle precisely once at terminal receipt, even when it is silent."""
    from ziwago.organism.trainer_handoff import data_sha256
    W = loop.w_projector
    now = data_sha256(W)
    if row["position"] == 0:
        if s.get("transaction") is not None:
            raise RuntimeError("Unsettled previous transaction")
        if row.get("projector_credit", {}).get("before_sha256", now) != now:
            raise RuntimeError("Content stage wrote projector unexpectedly")
        s["transaction"] = (row["index"], now)
        row["transaction_start_sha256"] = now
        return
    if row["position"] != 1 or s.get("transaction") != (row["index"]-1, now):
        raise RuntimeError("Missing or mutated pair-start projector")
    first = s["rows"][row["index"]-1]
    eos = loop.token_to_col[s["core"].eos_token_id]
    events=[];indices=[]
    for r in (first, row):
        d=r.get("projector_credit")
        if d is None:
            continue
        if d["before_sha256"] != now or d["after_sha256"] != now:
            raise RuntimeError("Staged proposal differs from exact pair-start W")
        events.append((torch.tensor(d["feature"],dtype=W.dtype),
            torch.tensor(d["error"],dtype=W.dtype),d["requested_gain"],loop.token_to_col[r["target_token_id"]]))
        indices.append(r["index"])
    history=s.setdefault("terminal_history",[])
    from .cam_pair_feedback import GUARDED_MODE
    guarded=s["mode"] in ("projector_deferred_guard",GUARDED_MODE)
    candidate,receipt=joint_step(W,events,eos=eos,history=[(v,f) for _,v,f in history],guarded=guarded)
    W.copy_(candidate)
    margin=receipt["current_eos_after"]
    floor=None if margin is None else terminal_floor(margin)
    receipt.update(indices=indices,before_sha256=now,after_sha256=data_sha256(W),
        guard_indices=[i for i,_,_ in history],new_terminal_floor=floor,
        terminal_eventful=bool(row.get("projector_credit")))
    if guarded and floor is not None:
        history.append((row["index"],events[-1][0].clone(),floor))
    row["projector_transaction"]=receipt
    # Distinguish physiology's update count from the deferred numerical write.
    # A content-only flush on terminal silence does not count as a new event.
    update["readout_update_norm"]=receipt["requested_update_norm"]
    update["readout_applied_delta_norm"]=receipt["applied_delta_norm"]
    s["transaction"]=None
