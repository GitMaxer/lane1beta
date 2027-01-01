"""Optional supervised readout transfer. Native SWR is evaluated separately."""
from __future__ import annotations

from functools import partial
from unittest.mock import patch

import torch

from tools.probes.native_full_vocab_retention import (
    ExternalEvaluationBackupCache, capture, frozen_competitor_fit, training_arrays,
)
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.trainer_handoff import data_sha256


def collect(core, train_cases, ids, free_rows):
    """Gather physical cues only from the training set and verify the word onset."""
    bank, records = {}, {}
    generate = partial(core.pure_neural_generate_response, query_preparation_mode="consistent")
    with patch.object(core, "pure_neural_generate_response", generate), ExternalEvaluationBackupCache() as cache:
        for case in train_cases:
            if case.split != "train" or case.key in bank:
                raise ValueError("unverified teaching item")
            x, y, record = capture(core, case, ids, cache, recovery=1, release=True)
            onset = record["positions"][0]
            ref = free_rows[case.key]["full_rank"][0]
            if any(onset[k] != ref[k] for k in ("feature_sha256", "eventful", "target")):
                raise RuntimeError("native teaching onset differs from free inference")
            records[case.key] = record
            if len(x) == 2:
                bank[case.key] = training_arrays([(x, y, record)])
            else:
                bank[case.key] = (torch.stack(x) if x else None, tuple(y))
    return bank, records


def confirmed(log):
    """Never infer transfer eligibility from a request, a gate flag or a chosen seed."""
    return [log["bank"][w["index"]]["case_id"] for w in log["writes"]
            if w["updates"] > 0 and w["changed"] > 0 and w["l1"] > 0]


def margins(w, bank):
    values = []
    for x, labels in bank.values():
        for i, t in enumerate(labels):
            scores = x[i] @ w
            if not torch.isfinite(scores).all():
                raise RuntimeError("nonfinite full-width score")
            gold = scores[t].clone()
            scores[t] = -torch.inf
            values.append(gold - scores.max())
    return torch.stack(values)


@torch.no_grad()
def transfer(loop, bank, replayed):
    """Only confirmed episode pairs enter the fit. Other training cues can veto a write."""
    require_quiescent_prediction_credit(loop, "SWR readout transfer")
    w = loop.w_projector
    ids = list(loop.token_ids)
    if (ids != list(range(w.size(1))) or w.dtype != torch.float32 or w.device.type != "cpu"
            or getattr(loop, "decoder_axis", None) is not None
            or not loop.learning_enabled or not loop.projector_updates_enabled
            or len(set(replayed)) != len(replayed) or not set(replayed).issubset(bank)):
        raise ValueError("inadmissible replay or decoder")
    admitted = [key for key in replayed if len(bank[key][1]) == 2]
    record = dict(replayed=replayed, admitted=admitted, before=data_sha256(w))
    if not admitted:
        return dict(record, skip="no_confirmed_pair", after=record["before"])
    x = torch.cat([bank[key][0] for key in admitted])
    y = [t for key in admitted for t in bank[key][1]]
    proposal, active, diagnostics = frozen_competitor_fit(w, x, y, ids, ridge=.1, max_iter=40)
    cols = list(active)
    unsupported = torch.ones(len(ids), dtype=torch.bool)
    unsupported[cols] = False
    frozen = data_sha256(w[:, unsupported])
    old = margins(w, bank)
    keep = old > 0
    start = w[:, cols]
    delta = proposal[:, cols] - start
    cap = .5 * float(start.norm())
    multiplier = min(1., cap / max(float(delta.norm()), 1e-12))
    record.update(active=cols, cap=cap, protected=int(keep.sum()), proposal=diagnostics,
                  margins_before=old.tolist(), frozen_before=frozen)
    for fraction in (1., .5, .25, .125, .0625, .03125, 0.):
        proposal[:, cols] = start + (multiplier * fraction) * delta
        scores = margins(proposal, bank)
        if (scores[keep] >= .5 * old[keep]).all():
            break
    if (data_sha256(w) != record["before"] or data_sha256(proposal[:, unsupported]) != frozen
            or not torch.isfinite(proposal).all() or w is not loop.w_projector):
        raise RuntimeError("projector changed during fit")
    movement = float((proposal[:, cols] - start).norm())
    if not movement <= cap + 1e-5:
        raise RuntimeError("readout movement outside budget")
    if movement:
        w[:, cols] = proposal[:, cols]
    if not torch.equal(margins(w, bank), scores) or not torch.equal(w, proposal):
        raise RuntimeError("rounded candidate did not survive installation")
    return dict(record, skip=None if movement else "no_safe_movement", fraction=fraction,
                scale=multiplier*fraction, movement=movement, margins_after=scores.tolist(),
                frozen_after=data_sha256(w[:, unsupported]), after=data_sha256(w))
