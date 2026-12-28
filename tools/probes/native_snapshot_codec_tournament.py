#!/usr/bin/env python3
"""Opt-in CPU private codec tournament on fresh public-BPE Flat owners.

Only a disposable CLI child process gets the private codec test binding.
No source/runtime/default/checkpoint change. Each invocation benchmarks one
arm; run separate same-host processes to compare peak RSS. The raw arm uses
the existing GenerationSnapshotBudget, not a second raw implementation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import gc
import hashlib
import json
from pathlib import Path
import math
import os
import random
import resource
import sys
import threading
import time
from types import SimpleNamespace
import zlib

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA, VOCAB_SIZE, panel, source_identity, verify_source_identity,
    check_vocab, generation,
)
from tools.probes.private_snapshot_codec import (
    CODECS, Packet, codec_available, encode, decode, shape_nbytes,
)
from ziwago.cortex import moe_cortex as mc
from ziwago.cortex.generation_snapshot_budget import GenerationSnapshotBudget
from ziwago.organism.flat import (
    ExternalEvaluationBackupCache, ZiwagoPureSynapticDialogueOrganismV14,
)
from ziwago.organism.trainer_handoff import data_sha256


ARMS = ("stock", "raw", "lz4", "zstd", "blosc2-shuffle", "blosc2-bitshuffle")
RAW_BUDGET = 256 * 1024 * 1024


def identity():
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("private_snapshot_codec.py", "native_snapshot_codec_tournament.py")}


@contextmanager
def private_codec_scope(arm):
    """Single-process research seam only; never use on a shared/live owner.

    Reuses actual export_runtime_paths, its exact native threshold, path
    inventory and memoized alias handling, plus actual load_runtime_tree.
    Stock calls original zlib compress/decompress. Candidate replaces only
    the module-local codec/class, restored on every exit. Raw uses stock
    GenerationSnapshotBudget (outside this instrumentation).
    """
    if arm not in ARMS or mc._generation_packing_enabled():
        raise ValueError("invalid or nested private codec trial")
    if arm not in ("stock", "raw") and not codec_available(arm):
        raise ImportError("optional codec unavailable: "+arm)
    original_zlib, original_class = mc.zlib, mc._PackedSynapse
    if original_zlib is not zlib:
        raise RuntimeError("foreign codec binding")
    stats = dict(pack_calls=0, unpack_calls=0, raw_bytes=0, payload_bytes=0,
                 pack_s=0., unpack_s=0.)

    def compressed(raw, level=1):
        start = time.perf_counter()
        if arm in ("stock", "raw"):
            result = original_zlib.compress(raw, level)
            stored = len(result)
        else:
            if level != 1:
                raise RuntimeError("unexpected stock codec level")
            result = encode(arm, raw)
            stored = len(result.payload)
        stats["pack_s"] += time.perf_counter()-start
        stats["pack_calls"] += 1
        stats["raw_bytes"] += memoryview(raw).nbytes
        stats["payload_bytes"] += stored
        return result

    def stock_decompressed(data):
        start = time.perf_counter()
        result = original_zlib.decompress(data)
        stats["unpack_s"] += time.perf_counter()-start
        stats["unpack_calls"] += 1
        return result

    @dataclass(frozen=True)
    class CandidatePackedSynapse:
        shape: tuple
        data: Packet

        def tensor(self):
            start = time.perf_counter()
            raw = decode(self.data, shape_nbytes(self.shape))
            result = torch.frombuffer(raw, dtype=torch.float32).view(self.shape)
            stats["unpack_s"] += time.perf_counter()-start
            stats["unpack_calls"] += 1
            return result

    mc.zlib = SimpleNamespace(compress=compressed, decompress=stock_decompressed)
    if arm not in ("stock", "raw"):
        mc._PackedSynapse = CandidatePackedSynapse
    try:
        yield stats
    finally:
        mc.zlib = original_zlib
        mc._PackedSynapse = original_class


def digest(core, *, project_cache_identity=False):
    # Immediate hash of owner export; not a new restoration path.
    state = core.export_runtime_state(reuse_tensors=True, versions={})
    if project_cache_identity:
        # Same narrow normalization as existing default parity probe. Raw
        # exact same-owner before/after hashes are retained separately.
        cache = state["core"].get("_apical_episode_cache")
        if cache is not None and cache.get("memory_stamp") is not None:
            names = ("w_ca3_attractors", "w_ca3_sdr", "w_ca3_salience",
                     "w_episode_trace", "w_episode_trace_len", "sdr_column_usage")
            rows = cache["memory_stamp"]["items"]
            if len(rows) != len(names):
                raise RuntimeError("unrecognized process-local cache witness")
            for name, row in zip(names, rows):
                v = row["items"]
                if len(v) != 6 or v[0] != name or type(v[1]) is not int or type(v[2]) is not int:
                    raise RuntimeError("unrecognized process-local cache field")
                v[1] = v[2] = 0
    return data_sha256(state)


@contextmanager
def rss_observer():
    proc = psutil.Process()
    initial = proc.memory_info().rss
    measure = {"rss_initial_bytes": initial, "rss_sample_peak_bytes": initial,
               "rss_samples": 1}
    stop = threading.Event()
    def sample():
        while not stop.wait(.01):
            v = proc.memory_info().rss
            measure["rss_sample_peak_bytes"] = max(measure["rss_sample_peak_bytes"], v)
            measure["rss_samples"] += 1
    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield measure
    finally:
        stop.set()
        worker.join()
        v = proc.memory_info().rss
        measure["rss_sample_peak_bytes"] = max(measure["rss_sample_peak_bytes"], v)
        measure["rss_samples"] += 1


def peak_rss_bytes():
    # Linux cloud only for this measurement; ru_maxrss has different
    # documented units on macOS, and resource is unavailable on Windows.
    if not sys.platform.startswith("linux"):
        return None
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024


def micro(core, emit):
    """Predeclared first four unique eligible tensors per field, live native.

    Actual observed initialized/evolved tensor bytes; no synthetic payload is
    passed off as native. Exact SHA is recorded, not the raw model tensor.
    """
    seen = set()
    counts = {"u_syn": 0, "eligibility": 0}
    for path in core.moe_cortex._dynamic_state_paths(False):
        field = path[-1]
        if field not in counts or counts[field] >= 4:
            continue
        value = mc._get_runtime_path(core.moe_cortex, path)
        if (not isinstance(value, torch.Tensor) or id(value) in seen
                or value.device.type != "cpu" or value.dtype != torch.float32
                or value.numel()*value.element_size() < mc._GENERATION_PACK_MIN_BYTES):
            continue
        seen.add(id(value))
        counts[field] += 1
        raw = value.detach().contiguous().numpy()
        expected = memoryview(raw).cast("B")
        sha = hashlib.sha256(expected).hexdigest()
        for codec in CODECS:
            if not codec_available(codec):
                emit(dict(stage="micro_skip", codec=codec, reason="unavailable"))
                continue
            t0 = time.perf_counter()
            packet = encode(codec, raw)
            t1 = time.perf_counter()
            restored = decode(packet, expected.nbytes)
            t2 = time.perf_counter()
            if memoryview(restored) != expected:
                raise RuntimeError("microbench bit mismatch")
            emit(dict(stage="micro", field=field, path=list(path), shape=list(value.shape),
                      codec=codec, raw_bytes=expected.nbytes, payload_bytes=len(packet.payload),
                      raw_sha256=sha, encode_s=t1-t0, decode_s=t2-t1, exact=True))
    emit(dict(stage="micro_terminal", sampled=counts))


def run(args, emit):
    begin = time.monotonic()
    source, probe = source_identity(), identity()
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    assets = {name: hashlib.sha256((args.assets/"data/gpt2"/name).read_bytes()).hexdigest()
              for name in LOCAL_ASSET_SHA}
    if assets != LOCAL_ASSET_SHA:
        raise ValueError("public tokenizer hashes changed")
    core = ZiwagoPureSynapticDialogueOrganismV14(
        root=args.assets, workers=1, cpu_threads=1, seed=args.seed,
        cortical_shape=(4, 512), speech_representation="coincidence",
        collect_telemetry=False,
    )
    try:
        cases, colors = panel(core, size="tiny")
        ids = tuple(range(VOCAB_SIZE)) if args.vocabulary == "full" else (
            *colors.values(), core.eos_token_id)
        if args.vocabulary == "full" and set(core._id_to_token_raw) != set(ids):
            raise RuntimeError("GPT2 vocabulary inventory changed")
        loop = core.spiking_language_loop
        loop.ensure_tokens(ids)
        check_vocab(core, ids)
        core.learning_enabled = False
        core.life.learning_enabled = False
        loop.learning_enabled = False
        core.online_learning_enabled = False
        core.dialogue_writes_enabled = False
        core.external_online_learning_allowed = False
        # Fixed, predeclared A train/heldout and B lexical prompts.
        selected = [next(c for c in cases if c.key == key) for key in
                    ("A-train-0-green", "A-train-0-yellow",
                     "A-heldout-0-green", "B-train-0-orange")]
        anchor = digest(core)
        projected_anchor = digest(core, project_cache_identity=True)
        emit(dict(stage="start", arm=args.arm, seed=args.seed, geometry=[4,512],
                  source=source, source_files=probe, assets=assets, torch=str(torch.__version__),
                  numpy=str(np.__version__), vocabulary_count=len(ids), full_vocab=args.vocabulary=="full",
                  vocabulary_sha256=data_sha256(list(ids)), initial_sha=anchor,
                  projected_initial_sha=projected_anchor, initial_peak_rss_bytes=peak_rss_bytes(),
                  cutoff=mc._GENERATION_PACK_MIN_BYTES, raw_budget=RAW_BUDGET,
                  panel=[c.key for c in selected], release_permitted=False))
        with ExternalEvaluationBackupCache() as cache:
            for index in range(args.repeats):
                if time.monotonic()-begin > args.max_seconds:
                    raise TimeoutError("bounded native codec trial expired")
                case = selected[index%len(selected)]
                budget = GenerationSnapshotBudget(RAW_BUDGET) if args.arm == "raw" else None
                gc.collect()
                with rss_observer() as mem:
                    t0 = time.perf_counter()
                    before = digest(core)
                    t1 = time.perf_counter()
                    if before != anchor:
                        raise RuntimeError("not exact initial native owner")
                    clock_before = int(core.chemistry.tick)
                    with private_codec_scope(args.arm) as stats:
                        with core.evaluation_context(external_backup_cache=cache, strict_content=True,
                                                     generation_snapshot_budget=budget):
                            result = generation(core, case.prompt, recovery=1, release=True, max_tokens=2)
                            clock_after = int(core.chemistry.tick)
                            tpost0 = time.perf_counter()
                            post = digest(core, project_cache_identity=True)
                            tpost1 = time.perf_counter()
                    t2 = time.perf_counter()
                    after = digest(core)
                    raw = {k:v for k,v in result.items() if k != "latency_ms"}
                    result_sha = data_sha256(raw)
                    t3 = time.perf_counter()
                if after != before or int(core.chemistry.tick) != clock_before:
                    raise RuntimeError("exact native rollback failure")
                check_vocab(core, ids)
                if not result.get("main_beam_entered") or not result.get("token_evidence_trace"):
                    raise RuntimeError("native beam entry/evidence missing")
                events = [row for row in result["token_evidence_trace"]]
                if not all(type(row.get("mesh_event_available")) is bool for row in events):
                    raise RuntimeError("missing actual event availability")
                b = budget.report() if budget else None
                if b is not None and (not b["accounting_valid"] or b["evaluation_active"]
                                      or b["live_uncompressed_payload_bytes"] != 0):
                    raise RuntimeError("raw budget lifetime failure")
                if args.arm == "raw" and (not b["unpacked_snapshots"] or stats["pack_calls"]):
                    raise RuntimeError("not a pure raw comparison (fallback or zero payload)")
                if args.arm != "raw" and (not stats["pack_calls"] or not stats["unpack_calls"]):
                    raise RuntimeError("actual native packing threshold not exercised")
                post_s = tpost1-tpost0
                emit(dict(stage="trial", arm=args.arm, index=index,
                          cache_phase="cold" if index == 0 else "warm", case_key=case.key,
                          eval_s=t2-t1-post_s, eval_plus_receipt_s=t3-t0,
                          before_digest_s=t1-t0, inside_post_digest_s=post_s,
                          after_digest_and_result_s=t3-t2, exact_restore=True,
                          native_ticks=clock_after-clock_before, result_sha=result_sha,
                          projected_post_sha=post, raw_before_sha=before, raw_after_sha=after,
                          eventful_positions=sum(row["mesh_event_available"] for row in events),
                          observed_positions=len(events), native_result=raw,
                          codec=stats, raw_budget=b, **mem, absolute_peak_rss_bytes=peak_rss_bytes()))
        if args.micro:
            with core.evaluation_context(strict_content=True):
                generation(core, selected[0].prompt, recovery=1, release=True, max_tokens=2)
                micro(core, emit)
        if digest(core) != anchor:
            raise RuntimeError("terminal native state mismatch")
        if probe != identity():
            raise RuntimeError("probe source changed")
        verify_source_identity(source, source_identity())
        emit(dict(stage="terminal", status="complete", arm=args.arm,
                  seconds=time.monotonic()-begin, exact_restore=True, release_permitted=False))
    finally:
        core.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--vocabulary", choices=("pilot","full"), default="pilot")
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--max-seconds", type=float, default=180.)
    p.add_argument("--micro", action="store_true")
    args = p.parse_args(argv)
    if not 0 <= args.seed < 2**32 or not 1 <= args.repeats <= 8 or not (
            math.isfinite(args.max_seconds) and 0 < args.max_seconds <= 600):
        p.error("invalid bounded run")
    if not sys.platform.startswith("linux"):
        p.error("this process-RSS tournament requires Linux")
    with args.output.open("x", encoding="utf-8") as handle:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=handle, flush=True)
        try:
            run(args, emit)
        except Exception as exc:
            emit(dict(stage="terminal_error", arm=args.arm, type=type(exc).__name__,
                      error=str(exc), release_permitted=False))
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
