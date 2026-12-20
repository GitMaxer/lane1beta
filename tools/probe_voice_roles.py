"""Role reversals in a compact Flat. Run only under limited_run.py."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from probe_voice_delivery import parent_id


def validate(rows, encode):
    groups = defaultdict(list)
    for r in rows:
        groups[r["pair"]].append(r)
    if len(set(r["prompt"] for r in rows)) != len(rows):
        raise ValueError("Duplicate prompt")
    by_split = defaultdict(set)
    for a, b in groups.values():
        if (a["split"] != b["split"] or a["answer"] != b["foil"]
                or b["answer"] != a["foil"] or a["answer"] == b["answer"]):
            raise ValueError("Invalid reversal")
        x, y = encode(a["prompt"]), encode(b["prompt"])
        if x == y or Counter(x) != Counter(y):
            raise ValueError("BPE multisets differ or order did not change")
        if encode(a["answer"])[0] == encode(b["answer"])[0]:
            raise ValueError("First decision cannot separate these names")
        by_split[a["split"]].add(frozenset((a["answer"], b["answer"])))
    if set(by_split) != {"train", "heldout"} or by_split["train"] & by_split["heldout"]:
        raise ValueError("Split leakage")
    trained = {r["answer"] for r in rows if r["split"] == "train"}
    if any(r["answer"] not in trained for r in rows):
        raise ValueError("Held-out answer has no training support")


def view(frames, kind):
    """Readout interventions only. Never change the cortical trajectory."""
    if kind == "self":
        return frames
    if kind == "addresses":
        # Relabel the complete Mesh output including any recurrent cells.
        # The zonal spike raster and the afferent vectors are left in place.
        return tuple(replace(f, mesh_activity=f.mesh_activity.roll(1, -1),
                             mesh_final_source=f.mesh_final_source.roll(1, -1))
                     for f in frames)
    if kind == "time":
        # Reverse complete packets relative to fixed physical clock labels.
        return tuple(replace(g, tick_id=f.tick_id)
                     for f, g in zip(frames, reversed(frames), strict=True))
    raise ValueError(kind)


def inspect(core, row, cfg, out, q, pole, raw, ids, logits):
    import torch
    loop = core.spiking_language_loop
    if not out.language_onset:
        raise ValueError("Expected first decision")
    frames = tuple(out.zone_event_frames)
    if not frames:
        raise ValueError("Missing physical ticks")
    a = core.encode_text(row["answer"])[0]
    b = core.encode_text(row["foil"])[0]
    measures = {}
    if loop.last_spike_nonzero:
        if list(ids) != list(loop.token_ids):
            raise ValueError("Vocabulary changed")
        for kind in ("self", "addresses", "time"):
            obj = copy(out)
            obj.zone_event_frames = view(frames, kind)
            probe = copy(loop)
            x = probe.cortical_features(obj)
            scores = x @ loop.w_projector
            if kind == "self":
                torch.testing.assert_close(x, loop.last_features, atol=0, rtol=0)
                torch.testing.assert_close(scores, logits, rtol=1e-5, atol=1e-6)
            measures[kind] = dict(winner=ids[int(scores.argmax())],
                margin=float(scores[ids.index(a)] - scores[ids.index(b)]),
                nll=float(-scores.log_softmax(0)[ids.index(a)]),
                logit_change=float((scores-logits).norm()),
                feature_change=float((x-loop.last_features).norm()))
    content = core.clause_content_ids(core.encode_text(row["prompt"]))
    signals = {
        "raw":raw, "content":core.compute_stimulus_vec64(content),
        "sdr":core.dendritic_plateau_readout._compute_cortical_sdr2048(content, normalize=False),
        "pole":pole, "query":q, "presented":out.presented_input,
        "ff_first":frames[0].zone_afferents,
        "ff":torch.stack([f.zone_afferents for f in frames]),
        "raster":torch.stack([f.spikes_by_zone for f in frames]),
        "source":torch.stack([f.mesh_final_source for f in frames]),
        "mesh":torch.stack([f.mesh_activity for f in frames]),
        "u":loop.last_features[:64], "features":loop.last_features, "logits":logits,
    }
    # For equal-length trajectories compare the exact tensors. Also retain
    # address support independent of latency for different-length dwells.
    signals["fired"] = signals["raster"].ne(0).any(0)
    signals["won"] = signals["source"].ge(0).any(0)
    return dict(target=a, foil=b, selected=list(core.last_selected_ca3_pole_indices),
                ticks=[int(f.tick_id) for f in frames], spikes=int(signals["raster"].count_nonzero()),
                winners=int((signals["source"]>=0).sum()), controls=measures,
                hashes={k:voice.fingerprint(v) for k,v in signals.items()}), {
                    k:v.detach().clone() for k,v in signals.items()}


def first(core, row, cfg):
    core.moe_cortex.release_fast_spike_adaptation()
    prompt = row["prompt"]
    raw = core.compute_stimulus_vec64(core.encode_text(prompt))
    q, poles, _ = core._prepare_language_query(
        prompt, raw, fast=True, query_preparation_mode=cfg["query_preparation_mode"],
        role_filler_bindings=core.role_filler_binder.extract_slot_bindings(prompt))
    if len(poles) != 1:
        raise RuntimeError("Single-clause experiment requires one pole")
    core.son_column.reset_for_new_stimulus(q, initial_epistemic_drive=1.0)
    q = core._decoder_query(q, poles)
    ids, scores, out, _ = core._language_token_distribution(
        q, [], 0, mesh_recovery_extra_windows=cfg["recovery"])
    return inspect(core, row, cfg, out, q, poles[0], raw, ids, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("voice_role_pairs.json"))
    parser.add_argument("--mode", choices=["native", "consistent", "phase"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--frames", type=Path, help="Record immutable first-step tensors for offline replay")
    args = parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    cfg = dict(seed=args.seed, width=256, columns=2, first_event=True,
               recovery=6, representation="coincidence", address="word-on-empty-v1",
               query_preparation_mode=args.mode)
    rows = voice.read(args.data)
    core = voice.build(cfg)
    validate(rows,core.encode_text)
    pairs = [(r["prompt"],r["answer"]) for r in rows if r["split"]=="train"]
    voice.record(stage="spec",cfg=cfg, data=args.data.name,
                 tokenizer=core.tokenizer_sha256, train=len(pairs), all_rows=len(rows))
    trained = voice.fit(core,cfg,pairs)
    loop = core.spiking_language_loop
    parent = parent_id(core)
    cache = {}
    if args.frames:
        import numpy as np
        args.frames.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.frames / "layout.npz", ids=np.array(loop.token_ids),
                            W=loop.w_projector.numpy(), E=loop.mesh_vector_encoder.numpy(),
                            T=loop.temporal_encoder.numpy())
    for index,row in enumerate(rows):
        with core.evaluation_context():
            report, state = first(core,row,cfg)
        if parent_id(core)!=parent:
            raise RuntimeError("First-step snapshot escaped")
        if args.frames:
            np.savez_compressed(args.frames / f"{index:03d}.npz",
                                tick=np.array(report["ticks"]),
                                **{k:v.numpy() for k,v in state.items()})
        free = voice.generate(core,row["prompt"],cfg,8)
        if parent_id(core)!=parent:
            raise RuntimeError("Generation snapshot escaped")
        first_id = [report["controls"]["self"]["winner"]] if report["controls"] else []
        if free["ids"][:1]!=first_id:
            raise RuntimeError("First step does not reproduce free generation")
        expected = core.encode_text(row["answer"])+[core.eos_token_id]
        voice.record(stage="free",split=row["split"],pair=row["pair"],expected=row["answer"],
                     exact=free["ids"]==expected, first=report, **free)
        if row["pair"] not in cache:
            cache[row["pair"]]=state
        else:
            previous=cache.pop(row["pair"])
            distance={k:float((v.double()-previous[k].double()).norm())
                      if v.shape==previous[k].shape else None for k,v in state.items()}
            voice.record(stage="distance",pair=row["pair"],split=row["split"],l2=distance)
    if cache or voice.frozen(core)!=trained["frozen"] or not torch.equal(loop.w_projector,trained["W"]):
        raise RuntimeError("Unpaired cases or weight drift")
    if args.save:
        with args.save.open("xb") as f:
            torch.save(trained,f)
    voice.record(stage="checked",parent=parent,frozen=voice.frozen(core),
                 projector=voice.fingerprint(loop.w_projector),ids=list(loop.token_ids))


if __name__=="__main__":
    main()
