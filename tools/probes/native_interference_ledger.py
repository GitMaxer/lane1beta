#!/usr/bin/env python3
"""Read-only native capture + independent one-step SLL writer diagnostics.

Uses a disposable fresh Flat on CPU, the existing native public BPE capture
and source/rollback guards, and a detached train-only A fit. Each B content
or EOS step applies the actual _update_projector to a CLONE, independently.
Not native online learning, not replay implementation, not a G3 gate. Full
vocabulary inference remains unchanged. This never loads/saves a checkpoint.
"""
from __future__ import annotations

import argparse
from functools import wraps
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA, VOCAB_SIZE, capture, check_vocab, digest, free,
    frozen_competitor_fit, panel, source_identity, training_arrays,
    verify_source_identity,
)
from tools.probes.sll_interference_ledger import (
    fixed_sgd_interference, margin_attribution,
)
from ziwago.cortex.spiking_language import _update_projector
from ziwago.organism.flat import (
    ExternalEvaluationBackupCache, ZiwagoPureSynapticDialogueOrganismV14,
)
from ziwago.organism.trainer_handoff import data_sha256


def adapter_identity():
    return {
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "ledger_sha256": hashlib.sha256(
            Path(__file__).with_name("sll_interference_ledger.py").read_bytes()
        ).hexdigest(),
    }


@torch.no_grad()
def capture_real(core, case, ids, cache):
    """Reuse existing authenticated train-only native teacher capture.

    capture() already checks actual physical subwindows, the decoder evidence
    and alignment of first teacher and free prefill. Observe actual full raw
    logits, preserving the original method and state; the first call is scout.
    Do not substitute detached scores for the raw observed online softmax.
    """
    name = "_language_token_distribution"
    original = getattr(core, name)
    had = name in vars(core)
    prior = vars(core).get(name)
    observations = []

    @wraps(original)
    def observer(*args, **kwargs):
        prefix = tuple(args[1] if len(args) > 1 else kwargs["prefix"])
        position = int(args[2] if len(args) > 2 else kwargs["pos"])
        tokens, logits, out, l5 = original(*args, **kwargs)
        if tuple(tokens) != tuple(ids) or not torch.isfinite(logits).all():
            raise RuntimeError("actual raw vocabulary/logit mismatch")
        observations.append((position, prefix, logits.detach().cpu().clone()))
        return tokens, logits, out, l5

    setattr(core, name, observer)
    try:
        cap = capture(core, case, ids, cache, recovery=1, release=True)
    finally:
        if had:
            setattr(core, name, prior)
        else:
            delattr(core, name)
    features, labels, receipt = cap
    expected = (case.target, core.eos_token_id)
    if len(observations) != 3 or len(receipt["positions"]) != 2:
        raise RuntimeError("expected one scout and two actual teacher positions")
    rows = {}
    ix = 0
    for pos, entry in enumerate(receipt["positions"]):
        observed_pos, prefix, scores = observations[pos + 1]
        if (observed_pos != pos or prefix != expected[:pos]
                or entry["position"] != pos or entry["target"] != expected[pos]
                or scores.shape != (len(ids),)):
            raise RuntimeError("teacher prefix/position mismatch")
        x = None
        if entry["eventful"]:
            x = features[ix]
            if labels[ix] != expected[pos] or data_sha256(x) != entry["feature_sha256"]:
                raise RuntimeError("eventful feature receipt mismatch")
            ix += 1
        rows[pos] = {"target": expected[pos], "eventful": entry["eventful"],
                     "read": x, "scores": scores, "receipt": entry,
                     "raw_score_sha256": data_sha256(scores)}
    if ix != len(features):
        raise RuntimeError("unaccounted physical reads")
    return cap, rows


def run(args, emit):
    start = time.monotonic()
    ticks = 0
    source = source_identity()
    adapter = adapter_identity()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    assets = {name: hashlib.sha256((args.assets / "data/gpt2" / name).read_bytes()).hexdigest()
              for name in LOCAL_ASSET_SHA}
    if assets != LOCAL_ASSET_SHA:
        raise ValueError("public tokenizer asset pin mismatch")
    core = ZiwagoPureSynapticDialogueOrganismV14(
        root=args.assets, workers=1, cpu_threads=1, seed=args.seed,
        cortical_shape=(4, 256), speech_representation="coincidence",
        collect_telemetry=False,
    )
    anchor = None
    try:
        cases, colors = panel(core, size="tiny")
        ids = tuple(range(VOCAB_SIZE))
        if set(core._id_to_token_raw) != set(ids):
            raise ValueError("actual BPE inventory mismatch")
        loop = core.spiking_language_loop
        loop.ensure_tokens(ids)
        check_vocab(core, ids)
        if getattr(loop, "decoder_axis", None) is not None:
            raise RuntimeError("unexpected decoder coordinates")
        core.learning_enabled = False
        core.life.learning_enabled = False
        loop.learning_enabled = False
        core.online_learning_enabled = False
        core.dialogue_writes_enabled = False
        core.external_online_learning_allowed = False
        anchor = loop.w_projector.detach().clone()
        initial = digest(core)
        non_w = digest(core, omit_W=True)
        a_train = [c for c in cases if c.family == "A" and c.split == "train"]
        a_cases = [c for c in cases if c.family == "A"]
        # Fixed selection before scores are observed; no best-of-B search.
        b_case = next(c for c in cases if c.family == "B" and c.split == "train")
        emit({"stage": "start", **source, **adapter, "torch_version": str(torch.__version__),
              "assets_sha256": assets, "seed": args.seed, "geometry": [4, 256],
              "vocabulary_count": len(ids), "vocabulary_sha256": data_sha256(list(ids)),
              "initial_sha": initial, "non_w_sha": non_w, "b_case": b_case.key,
              "fixed_gain": args.gain, "max_ticks": args.max_ticks,
              "max_seconds": args.max_seconds, "release_permitted": False})

        def guard(extra=0):
            nonlocal ticks
            ticks += extra
            if ticks > args.max_ticks or time.monotonic() - start > args.max_seconds:
                raise TimeoutError("bounded diagnostic budget reached")

        def install(w):
            with torch.no_grad():
                loop.w_projector.copy_(w)
            check_vocab(core, ids)
            if digest(core, omit_W=True) != non_w:
                raise RuntimeError("non-W state changed at diagnostic boundary")

        def observed(c, phase):
            guard()
            before = digest(core)
            with ExternalEvaluationBackupCache() as cache:
                cap, rows = capture_real(core, c, ids, cache)
            guard(cap[2]["physical_ticks"])
            if before != digest(core):
                raise RuntimeError("capture restoration failed")
            emit({"stage": "native_capture", "phase": phase, **cap[2],
                  "raw_score_sha256": {str(p): r["raw_score_sha256"] for p, r in rows.items()},
                  "exact_restore": True})
            return cap, rows

        def evaluate(phase):
            out = {}
            before = digest(core)
            with ExternalEvaluationBackupCache() as cache:
                for c in a_cases:
                    guard()
                    result = free(core, c, ids, cache, recovery=1, release=True, max_tokens=3)
                    guard(result["physical_ticks"])
                    out[c.key] = result["exact_eos"]
                    emit({"stage": "native_free", "phase": phase, "result": result})
            if before != digest(core):
                raise RuntimeError("free evaluation restoration failed")
            return out

        a_initial = [observed(c, "A_train")[0] for c in a_train]
        if not any(cap[0] for cap in a_initial):
            emit({"stage": "terminal", "status": "no_A_events",
                  "ticks": ticks, "release_permitted": False})
            return
        x, y = training_arrays(a_initial)
        w_a, support, fit_info = frozen_competitor_fit(
            anchor, x, y, ids, max_iter=args.fit_steps, ridge=.1
        )
        guard()
        install(w_a)
        emit({"stage": "A_fit", **fit_info, "support": list(support),
              "W_sha256": data_sha256(w_a), "native_online_learning": False})
        old = {}
        for c in a_train:
            _, old[c.key] = observed(c, "A_before_B")
        a_before = evaluate("A_before_B")
        _, b_rows = observed(b_case, "B_before_step")
        arm_results = []
        for b_pos, b in b_rows.items():
            guard()
            if not b["eventful"]:
                emit({"stage": "B_step", "position": b_pos, "target": b["target"],
                      "status": "no_mesh_event", "applied": False})
                continue
            # Actual writer on a standalone clone. Each arm starts from W_A.
            z = b["read"].to(w_a)
            p = torch.softmax(b["scores"].to(w_a), dim=0)
            error = -p.clone()
            error[b["target"]] += 1.
            trial = w_a.clone()
            with torch.no_grad():
                requested, applied = _update_projector(
                    trial, z, error, args.gain, optimizer="sgd", weight_decay=0.
                )
            if digest(core, omit_W=True) != non_w or not torch.equal(loop.w_projector, w_a):
                raise RuntimeError("detached writer changed live parent")
            emit({"stage": "B_step", "position": b_pos, "target": b["target"],
                  "status": "detached_writer", "applied": True,
                  "requested_update_norm": requested, "represented_delta_norm": applied,
                  "before_W_sha256": data_sha256(w_a), "after_W_sha256": data_sha256(trial),
                  "actual_pre_step_raw_score_sha256": b["raw_score_sha256"],
                  "native_online_learning": False})
            install(trial)
            for c in a_train:
                _, after = observed(c, f"A_after_B_{b_pos}")
                for a_pos, a in old[c.key].items():
                    final = after[a_pos]
                    att = margin_attribution(
                        w_a.numpy(), trial.numpy(), token_ids=ids, target=a["target"],
                        eos=core.eos_token_id,
                        read_before=a["read"].numpy() if a["eventful"] else None,
                        read_after=final["read"].numpy() if final["eventful"] else None,
                        event_before=a["eventful"], event_after=final["eventful"],
                        candidate_ids=(b["target"],),
                    )
                    fixed = None
                    if a["eventful"] and a["target"] != b["target"]:
                        fixed = fixed_sgd_interference(
                            w_a.numpy(), trial.numpy(), token_ids=ids,
                            old_target=a["target"], new_target=b["target"],
                            read_old=a["read"].numpy(), read_new=z.numpy(),
                            probabilities=p.numpy(), gain=args.gain,
                        )
                    emit({"stage": "pair_ledger", "B_position": b_pos, "A_key": c.key,
                          "A_position": a_pos, "A_raw_before": a["receipt"],
                          "A_raw_after": final["receipt"], "attribution": att,
                          "fixed_sgd_pair": fixed})
            a_after = evaluate(f"A_after_B_{b_pos}")
            acquired = [key for key, value in a_before.items() if value]
            result = {"B_position": b_pos, "A_acquired_denominator": len(acquired),
                      "A_retained": sum(a_after[key] for key in acquired),
                      "A_retention_defined": bool(acquired),
                      "A_before": a_before, "A_after": a_after}
            arm_results.append(result)
            emit({"stage": "arm_result", **result})
            install(w_a)
            del trial
        install(anchor)
        if digest(core) != initial:
            raise RuntimeError("terminal runtime restoration failed")
        verify_source_identity(source, source_identity())
        if adapter != adapter_identity():
            raise RuntimeError("diagnostic source changed")
        emit({"stage": "terminal", "status": "complete", "ticks": ticks,
              "seconds": time.monotonic() - start, "exact_restore": True,
              "arms": arm_results, "release_permitted": False,
              "claim": "actual event capture; detached writer only, not online learning or G3"})
    finally:
        if anchor is not None:
            with torch.no_grad():
                loop.w_projector.copy_(anchor)
        core.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--gain", type=float, default=.1)
    p.add_argument("--fit-steps", type=int, default=30)
    p.add_argument("--max-ticks", type=int, default=3000)
    p.add_argument("--max-seconds", type=float, default=300.)
    args = p.parse_args(argv)
    if (not 0 <= args.seed < 2**32 or not math.isfinite(args.gain) or not 0 < args.gain <= 1
            or not 1 <= args.fit_steps <= 60 or not 1 <= args.max_ticks <= 5000
            or not math.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 600):
        p.error("invalid bounded research settings")
    with args.output.open("x", encoding="utf-8") as handle:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=handle, flush=True)
        try:
            run(args, emit)
        except Exception as exc:
            emit({"stage": "terminal_error", "type": type(exc).__name__,
                  "error": str(exc), "release_permitted": False})
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
