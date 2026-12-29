"""Instrument one actual NREM bout without changing its gates, writes or trajectory rule."""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from unittest.mock import patch

import torch

from ziwago.memory.hippocampus import SWR_ACH_MAX, SWR_ADENOSINE_THRESHOLD, _swr_window
from ziwago.organism.trainer_handoff import data_sha256

from .priority import condition_windows


def physiology(core):
    c = core.chemistry
    return dict(tick=int(c.tick), phase=c.phase, ach=float(c.s.ach), ado=float(c.zone_ado.mean()),
                atp=float(c.zone_atp.mean()), pressure=float(c.process_s),
                load=float(c.zone_load.mean()), vlpo=float(c.vlpo), ox=float(c.s.ox))


def native_bank(core, train_cases):
    """Match complete token keys and check terminal provenance, never match by color alone."""
    keys = {}
    for case in train_cases:
        if case.split != "train":
            raise ValueError("heldout episode")
        targets = [case.target, core.eos_token_id]
        key = ":".join(map(str, [*core.encode_text(case.prompt), -1, *targets]))
        if key in keys:
            raise ValueError("duplicate language episode")
        keys[key] = (case.key, targets)
    h = core.life.hippo
    owner = getattr(h, "episodic", h)
    rows = []
    for episode in owner.episodes:
        if len(episode) <= 5 or not isinstance(episode[5], dict):
            raise ValueError("unexpected non-language episode")
        payload = episode[5]
        key = payload["key"]
        case_id, targets = keys.pop(key, (None, None))
        receipt = payload["learning_receipt"]
        if (case_id is None or payload["target_ids"] != targets
                or receipt["prefix_ids"] != targets[:-1]
                or receipt["target_token_id"] != targets[-1] or receipt["target_position"] != 1):
            raise ValueError("episode does not identify a unique trained trajectory")
        rows.append(dict(case_id=case_id, targets=targets, key=key, payload=data_sha256(payload),
                         pair_id=receipt["pair_id"], loss_status=receipt["loss_status"]))
    if keys or not rows:
        raise ValueError("incomplete episodic bank")
    return owner, rows


def reweight(prepared, risks, selective):
    """Change only the start probabilities. Keep the native automatic direction and width."""
    populations, errors, epochs, interleaved, prior, k = prepared
    windows = [_swr_window(i, k, len(prior), "auto", errors)[1] for i in range(len(prior))]
    weights, scores = condition_windows(prior.tolist(), windows, risks)
    effective = prior.new_tensor(weights) if selective else prior
    plan = dict(prior=prior.tolist(), probabilities=effective.tolist(), windows=windows,
                scores=scores, errors=errors.tolist(), width=k, interleaved=interleaved,
                expected=sum(p*s for p, s in zip(effective.tolist(), scores)))
    return (populations, errors, epochs, interleaved, effective, k), plan


@torch.no_grad()
def apical_margins(core, episodes):
    """Local content-channel diagnostic. It does not replace free generation."""
    # The native sparse scorer caches last_sparse_rows on its receiver.
    ro = copy(core.dendritic_plateau_readout)
    result = []
    for ep in episodes:
        payload = ep[5]
        target = ro.tok_to_col[payload["target_ids"][0]]
        code = ro.apical_episode_code(payload["query"].flatten())
        scores = ro.apical_logits(code).flatten()
        if len(scores) != len(ro.col_to_tok) or not torch.isfinite(scores).all():
            raise ValueError("invalid active apical vocabulary")
        other = torch.cat((scores[:target], scores[target+1:]))
        result.append(float(scores[target]-other.max()))
    return result


@contextmanager
def observe_bout(runtime, train_cases, danger, selective):
    core = runtime.core_organism
    owner, rows = native_bank(core, train_cases)
    if set(danger) != {r["case_id"] for r in rows}:
        raise ValueError("risk bank mismatch")
    risks = [danger[r["case_id"]]["risk"] for r in rows]
    original_prepare = owner._prepare_swr_replay
    original_factory = runtime._swr_language_replay_writer
    matrix = core.dendritic_plateau_readout.w_swr_dend_out
    log = dict(bank=rows, risks=risks, selective=selective, plan=None, writes=[])
    by_key = {r["key"]: i for i, r in enumerate(rows)}

    def prepare(learn):
        prepared = original_prepare(learn)
        state = physiology(core)
        monitor = core.life.sleep_report["hippocampus_swr_gate"]
        if (not learn or log["plan"] is not None or state["phase"] != "nrem"
                or state["ado"] < SWR_ADENOSINE_THRESHOLD or state["ach"] > SWR_ACH_MAX
                or monitor["swr_attempt_sample_source"] != "physical_tick"
                or not core.learning_enabled or not core.life.learning_enabled
                or [data_sha256(e[5]) for e in owner.episodes] != [r["payload"] for r in rows]):
            raise RuntimeError("unverified SWR admission")
        actual, plan = reweight(prepared, risks, selective)
        log.update(plan=plan, at=state, before=data_sha256(matrix),
                   margins_before=apical_margins(core, owner.episodes))
        return actual

    def factory(stats):
        original = original_factory(stats)

        def write(payload, error):
            index = by_key[payload["key"]]
            if log["plan"] is None or data_sha256(payload) != rows[index]["payload"]:
                raise RuntimeError("unmatched SWR writer")
            prior = matrix.clone()
            count = stats["apical_replay_updates"]
            result = original(payload, error)
            delta = matrix - prior
            log["writes"].append(dict(index=index, tick=int(core.chemistry.tick),
                                      updates=stats["apical_replay_updates"]-count,
                                      l1=float(delta.abs().sum()), changed=int(delta.count_nonzero())))
            return result
        return write

    with patch.object(owner, "_prepare_swr_replay", prepare), \
         patch.object(runtime, "_swr_language_replay_writer", factory):
        yield log
    if log["plan"] is not None:
        if matrix is not core.dendritic_plateau_readout.w_swr_dend_out:
            raise RuntimeError("SWR matrix replaced")
        log.update(after=data_sha256(matrix), margins_after=apical_margins(core, owner.episodes))
