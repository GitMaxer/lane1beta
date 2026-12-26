"""Offline, paired single-contact interventions on small CPU Coincidence SLLs."""
from copy import deepcopy

import torch

from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.core.synapse import SPARSE_INPUT_THRESHOLD
from ziwago.cortex.afferent_delivery import current_delivery
from ziwago.cortex.spiking_language import (
    require_quiescent_prediction_credit, without_prediction_credit,
)
from ziwago.organism.trainer_handoff import data_sha256


def _fingerprint(loop):
    return data_sha256((loop.moe_cortex.export_state_dict(), loop.export_state_dict()))


def presentation(loop, x, *, onset, teacher=None):
    """One physical tick. Only training supplies a label, after the forward."""
    def cortex(signal):
        out = loop.moe_cortex.step(x_in=signal, learn=False)
        out.language_onset = onset
        return out

    if teacher is not None:
        return loop.step(x, loop.token_ids, target_token=teacher, learn=True,
                         cortical_step=cortex)
    with without_prediction_credit(loop):
        return loop.step(x, loop.token_ids, learn=False, cortical_step=cortex)


def _observe(out, scores, column, zone, post, pre):
    frame, = out.zone_event_frames
    routed = zone in frame.active_zone_ids
    afferent = frame.zone_afferents[zone, 0, pre]
    exposed = routed and bool(afferent.abs() > SPARSE_INPUT_THRESHOLD)
    if exposed and column.w_ff.enable_block_sparse:
        pre_gate, post_gate = column._last_ff_transmission_gate
        exposed = bool(pre_gate[0, pre] & post_gate[0, post])
    tensors = (scores, frame.spikes_by_zone, frame.mesh_activity, afferent)
    if not all(bool(torch.isfinite(t).all()) for t in tensors):
        raise ValueError("Nonfinite cortical evidence")
    return dict(tick=frame.tick_id, routed=routed, exposed=exposed,
                spikes=frame.spikes_by_zone.clone(), mesh=frame.mesh_activity.clone(),
                source=frame.mesh_final_source.clone(), scores=scores.clone())


def _fixed_weight_sha(loop):
    """Fingerprint all principal frozen Cortex/Mesh/readout weights."""
    cortex = loop.moe_cortex
    mesh = cortex.synaptic_mesh
    return data_sha256({
        "cortex": [(syn.w_slow, syn.w_fast) for col in cortex.columns
                   for syn in (col.w_ff, col.w_fb, col.w_rec)],
        "mesh": (mesh.zone_connection_weights, mesh.recurrent_connection_weights,
                 mesh.zone_targets, mesh.recurrent_targets),
        "router": cortex.w_router,
        "projector": loop.w_projector,
    })


def _mask_sha(loop):
    return data_sha256([syn.mask for col in loop.moe_cortex.columns
                        for syn in (col.w_ff, col.w_fb, col.w_rec)])


def _replay(loop, pair, edge, arm):
    # Owned streams travel with the copy. Restore any legacy CPU draws too.
    with torch.random.fork_rng(devices=[]):
        trial = deepcopy(loop)
        zone, post, pre = edge
        column = trial.moe_cortex.columns[zone]
        syn = column.w_ff
        if arm != "intact":
            syn.mask = syn.mask.clone()
            syn.mask[post, pre] = False
            if arm == "restored":
                syn.mask[post, pre] = True
        weight_sha = _fixed_weight_sha(loop)
        mask_sha = _mask_sha(trial)
        if _fixed_weight_sha(trial) != weight_sha:
            raise RuntimeError("Fixed weights changed before replay")
        observations = []
        for index, signal in enumerate(pair):
            scores, out = presentation(trial, signal.clone(), onset=index == 0)
            observations.append(_observe(out, scores, column, *edge))
        if observations[1]["tick"] != observations[0]["tick"] + 1:
            raise RuntimeError("Expected consecutive physical ticks")
        if (_fixed_weight_sha(trial) != weight_sha
                or _mask_sha(trial) != mask_sha
                or bool(syn.mask[post, pre]) != (arm != "ablated")):
            raise RuntimeError("Weights or intervention changed during replay")
        return observations


def _decision(frames, tokens, target):
    scores = frames[-1]["scores"].double()
    idx = tokens.index(target)
    rival = torch.cat((scores[:idx], scores[idx + 1:])).max()
    event = [bool((f["source"] >= 0).any()) for f in frames]
    tied = int((scores == scores.max()).sum()) > 1
    winner = None if tied or not event[-1] else tokens[int(scores.argmax())]
    return dict(cue_event=event[0], query_event=event[1], tied=tied, winner=winner,
                correct=winner == target, grounded_correct=all(event) and winner == target,
                target_margin=float(scores[idx] - rival),
                target_nll=float(-scores.log_softmax(0)[idx]), scores=scores.tolist())


def _difference(a, b):
    if a["tick"] != b["tick"]:
        raise RuntimeError("Counterfactual tick mismatch")
    return dict(tick=a["tick"], routed=a["routed"], exposed=a["exposed"],
                intact_spikes=int(a["spikes"].count_nonzero()),
                ablated_spikes=int(b["spikes"].count_nonzero()),
                spike_flips=int((a["spikes"] != b["spikes"]).sum()),
                mesh_l1=float((a["mesh"].double() - b["mesh"]).abs().sum()),
                source_changes=int((a["source"] != b["source"]).sum()),
                score_l1=float((a["scores"].double() - b["scores"]).abs().sum()))


def summarize(rows):
    """Report accuracy and retention with their separate denominators."""
    eligible = [r for r in rows if r["intact"]["grounded_correct"]]
    kept = sum(r["ablated"]["grounded_correct"] for r in eligible)
    return dict(
        trials=len(rows),
        cue_exposed=sum(r["ticks"][0]["exposed"] for r in rows),
        query_exposed=sum(r["ticks"][1]["exposed"] for r in rows),
        intact_correct=sum(r["intact"]["correct"] for r in rows),
        ablated_correct=sum(r["ablated"]["correct"] for r in rows),
        eligible=len(eligible), retained=kept, lost=len(eligible) - kept,
        retention=kept / len(eligible) if eligible else None,
        gained=sum(r["ablated"]["grounded_correct"] and not r["intact"]["grounded_correct"]
                   for r in rows),
        cue_event_lost=sum(r["intact"]["cue_event"] and not r["ablated"]["cue_event"]
                           for r in rows),
        ablated_query_silent=sum(not r["ablated"]["query_event"] for r in rows),
        ablated_ties=sum(r["ablated"]["tied"] for r in rows),
        spike_flips=sum(d["spike_flips"] for r in rows for d in r["ticks"]),
        query_scores_changed=sum(r["ticks"][1]["score_l1"] > 0 for r in rows),
        changed_decisions=sum(r["intact"]["winner"] != r["ablated"]["winner"] for r in rows),
        mean_margin_drop=(sum(r["margin_drop"] for r in rows) / len(rows) if rows else None),
    )


@torch.no_grad()
def probe_synaptic_importance(loop, pairs, targets, *, zone, post, pre):
    """Replay independent [case, cue/query, 64] probes from one paused CPU state.

    Test a single active FF contact, addressed as mask[post, pre]. Use only
    standalone small loops, outside live ticks or concurrent RNG consumers.
    No targets enter either forward. Exposure means an open, driven input,
    irrespective of the contact's weight or the downstream response.
    """
    if (not isinstance(loop, CoincidenceLanguageLoop) or loop.mode != "normal"
            or loop.trace_control != "native" or loop._active_role_aligned_trace is not None
            or current_delivery() is not None or not loop.moe_cortex.capture_zone_afferents):
        raise ValueError("Expected a standalone native Coincidence SLL")
    require_quiescent_prediction_credit(loop, "synaptic ablation")
    tokens = list(loop.token_ids)
    targets = list(targets)
    if (len(tokens) < 2 or len(set(tokens)) != len(tokens)
            or not targets or any(type(t) is not int or t not in tokens for t in targets)):
        raise ValueError("Expected known targets and at least two unique tokens")
    if (not isinstance(pairs, torch.Tensor) or pairs.shape != (len(targets), 2, 64)
            or pairs.dtype != torch.float32 or pairs.device.type != "cpu"
            or not bool(torch.isfinite(pairs).all())):
        raise ValueError("Expected finite CPU float32 inputs [cases, 2, 64]")
    edge = (zone, post, pre)
    columns = loop.moe_cortex.columns
    if any(type(i) is not int or i < 0 for i in edge) or zone >= len(columns):
        raise ValueError("Invalid FF coordinate")
    syn = columns[zone].w_ff
    if post >= syn.n_post or pre >= syn.n_pre or not bool(syn.mask[post, pre]):
        raise ValueError("Expected an active FF contact")
    if (loop.w_projector.device.type != "cpu"
            or any(c.w_ff.w_slow.device.type != "cpu" for c in columns)):
        raise ValueError("CPU only")
    before = _fingerprint(loop)
    rows = []
    for case, (pair, target) in enumerate(zip(pairs, targets)):
        intact = _replay(loop, pair, edge, "intact")
        ablated = _replay(loop, pair, edge, "ablated")
        restored = _replay(loop, pair, edge, "restored")
        if data_sha256(intact) != data_sha256(restored):
            raise RuntimeError("Restored control did not reproduce the intact observations")
        a, b = (_decision(frames, tokens, target) for frames in (intact, ablated))
        rows.append(dict(case=case, target=target, intact=a, ablated=b,
                         margin_drop=a["target_margin"] - b["target_margin"],
                         nll_increase=b["target_nll"] - a["target_nll"],
                         ticks=[_difference(x, y) for x, y in zip(intact, ablated)]))
    if before != _fingerprint(loop):
        raise RuntimeError("Source changed during counterfactual probe")
    return dict(edge=dict(zone=zone, post=post, pre=pre, slow=float(syn.w_slow[post, pre]),
                          fast=float(syn.w_fast[post, pre])),
                tokens=tokens, source_sha256=before, probes_sha256=data_sha256((pairs, targets)),
                restored_matches=len(rows), summary=summarize(rows), cases=rows,
                diagnosis_only=True, release_permitted=False)
