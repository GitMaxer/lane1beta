"""Real disk/private rollback seam qualification on a disposable tiny Flat.

Uses repository test fixture tiny_core (2x32, synthetic token vocabulary);
actual native owner and private backup mechanisms, not trained full BPE. All
temporary state stays under a fresh directory, no user files or checkpoints.
Run from pinned repo root; use one Torch/BLAS thread and a reviewed writable
temporary directory. No assertions are optional.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time
import tracemalloc
from unittest.mock import patch

import numpy as np
import torch

from ziwago.organism import flat
from ziwago.organism.trainer_handoff import data_sha256
from test_v19_spiking_language import tiny_core
import bounded_readinto as candidate

PIN = "4aa429014f4a06ddc96b5140081389e98d477b6b"


def emit(kind, **kw):
    print(json.dumps({"kind": kind, **kw}, sort_keys=True), flush=True)


def source_pin():
    root = Path(flat.__file__).resolve().parents[2]
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    ref = git("rev-parse", "HEAD")
    subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", PIN, ref], check=True)
    # A branch with detached reports only remains reproducible; never silently
    # repin an altered native source or fixture.
    paths = ("ziwago", "training", "train_ziwago_v14_pure_synaptic_dialogue.py",
             "train_ziwago_v9_gpt2vocab.py", "tests/test_v19_spiking_language.py")
    for path in paths:
        if git("rev-parse", f"{PIN}:{path}") != git("rev-parse", f"HEAD:{path}"):
            raise RuntimeError(f"unqualified native source/fixture {path}")
    subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", *paths], check=True)
    blob = git("rev-parse", "HEAD:ziwago/organism/flat.py")
    raw = Path(flat.__file__).read_bytes()
    actual_git_blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if actual_git_blob != blob:
        raise RuntimeError("runtime file differs from pinned flat.py")
    emit("source", pin=PIN, actual_checkout=ref, flat_blob=blob, flat_sha256=hashlib.sha256(raw).hexdigest(),
         torch=torch.__version__, device="cpu", threads=torch.get_num_threads(),
         chunk_limit=flat._EVALUATION_BACKUP_CHUNK_BYTES)


def make_owner(tokens):
    random.seed(71)
    np.random.seed(71)
    torch.manual_seed(71)
    c = tiny_core()
    c.spiking_language_loop.ensure_tokens(list(range(tokens)))
    return c


def call_case(mode, condition):
    c = make_owner(600)
    bank = c.spiking_language_loop.w_projector
    assert bank.numel() * bank.element_size() >= 1 << 20
    anchor = data_sha256(c.export_runtime_state())
    before = data_sha256(bank)
    cache = flat.ExternalEvaluationBackupCache() if condition in ("rebind_cache", "clean_cache", "corrupt_cache") else None
    target = flat._restore_runtime_tensor_backup if mode == "stock" else candidate.restore_readinto
    calls = []

    def spy(t, p, b):
        calls.append({"actual_bank": t is bank, "capacity": candidate.buffer_capacity(t),
                      "chunks": len(b["chunk_sha256"])})
        return target(t, p, b)

    try:
        # Count actual repair seam invocations, not total evaluation copies.
        with patch.object(flat, "_restore_runtime_tensor_backup", side_effect=spy):
            if cache is not None:
                with c.evaluation_context(external_backup_cache=cache, strict_content=True):
                    pass
                assert cache.misses == 1
            if condition == "corrupt_cache":
                _, path, records, *_ = cache._entry
                rec = records[id(bank)]
                with path.open("r+b") as stream:
                    stream.seek(rec["offset"] + bank.numel() * bank.element_size() - 4)
                    value = stream.read(1)
                    assert len(value) == 1
                    stream.seek(-1, os.SEEK_CUR)
                    stream.write(bytes([value[0] ^ 1]))
            mutated = None
            try:
                with c.evaluation_context(external_backup_cache=cache, strict_content=True):
                    # Exercise RNG rollback of native transaction even during
                    # deliberate mutation; no artificial replacement of owner.
                    random.random()
                    np.random.random()
                    torch.rand(())
                    if condition == "raw_data":
                        v = bank._version
                        bank.data.add_(.25)
                        assert bank._version == v
                    elif condition in ("versioned", "rebind_cache", "corrupt_cache"):
                        bank.add_(.25)
                        if condition == "rebind_cache":
                            c.spiking_language_loop.w_projector = bank.clone().fill_(2)
                    elif condition not in ("clean_cache",):
                        raise AssertionError(condition)
                    mutated = data_sha256(bank)
            except RuntimeError as err:
                error = str(err)
            else:
                error = None
            live = c.spiking_language_loop.w_projector
            after = data_sha256(c.export_runtime_state())
            if condition == "corrupt_cache":
                # Fail-closed: no corrupt write, no completed graph restore.
                assert error and "source repair failed" in error and "before-image digest mismatch" in error
                assert live is bank and data_sha256(bank) == mutated and mutated != before
                assert c._evaluation_restore_failed["large_tensor_sources_repaired"] is False
                artifact = Path(c._evaluation_rollback_artifact)
                assert artifact.is_file()
                assert cache._entry is None and not cache._active
                assert after != anchor
            else:
                assert after == anchor and data_sha256(live) == before and data_sha256(bank) == before
                if condition == "clean_cache":
                    assert error is None and calls == []
                else:
                    assert error and "disk-backed rollback restored them before aborting" in error
                    assert len(calls) == 1 and calls[0]["actual_bank"]
                    if condition == "raw_data":
                        assert "content_sha_mismatch" in error
                artifact = None
            emit("native_case", mode=mode, condition=condition, anchor=anchor,
                 after=after, raw_bank_before=before, raw_bank_after=data_sha256(live),
                 same_owner_whole=after == anchor, same_bank_bytes=data_sha256(live) == before,
                 backup_artifact_retained=artifact is not None, error_class=(
                    "none" if error is None else ("corrupt_refusal" if condition == "corrupt_cache" else "mutation_abort_after_repair")),
                 calls=calls, bank_shape=list(bank.shape), bank_bytes=bank.numel()*bank.element_size(),
                 cache_hits=cache.hits if cache is not None else None,
                 cache_misses=cache.misses if cache is not None else None)
    finally:
        if cache is not None:
            cache.close()
        c.close()


def checkpoint_case(mode):
    # Private actual high-level checkpoint failure transaction, no checkpoint
    # file loaded (on purpose). Exercise second native caller's repair seam.
    c = make_owner(600)
    bank = c.spiking_language_loop.w_projector
    anchor = data_sha256(c.export_runtime_state())
    before = data_sha256(bank)
    target = flat._restore_runtime_tensor_backup if mode == "stock" else candidate.restore_readinto
    calls = []

    def spy(t, p, b):
        calls.append(t is bank)
        return target(t, p, b)

    try:
        with patch.object(flat, "_restore_runtime_tensor_backup", side_effect=spy):
            try:
                with flat._checkpoint_restore_transaction(c):
                    bank.add_(.25)
                    random.random()
                    np.random.random()
                    torch.rand(())
                    raise RuntimeError("intentional detached checkpoint failure")
            except RuntimeError as err:
                assert str(err) == "intentional detached checkpoint failure"
            else:
                raise AssertionError("checkpoint failure suppressed")
        after = data_sha256(c.export_runtime_state())
        assert calls == [True] and after == anchor and data_sha256(bank) == before
        emit("checkpoint_case", mode=mode, whole_exact=True, anchor=anchor, after=after,
             bank_sha=before, actual_bank_repair_calls=len(calls),
             error_class="original_intentional_failure_rethrown")
    finally:
        c.close()


def benchmark(directory):
    c = make_owner(4096)
    try:
        native_anchor = data_sha256(c.export_runtime_state())
        native = c.spiking_language_loop.w_projector
        target = native.detach().clone()
        # Real stock private before-image file for the copied actual native W.
        # Timing covers restore only, not backup creation, full strict
        # evaluation, or the user's real full-size model.
        path = directory / "native-projector.bin"
        meta = flat._write_runtime_tensor_backups({id(target): (target, target._version)}, path)[id(target)]
        expected = data_sha256(native)
        functions = {"stock": flat._restore_runtime_tensor_backup, "readinto": candidate.restore_readinto}
        chunks = len(meta["chunk_sha256"])
        assert chunks >= 2
        # Separate warm-up, exact parity and version events.
        for mode, fn in functions.items():
            target.fill_(0)
            v = target._version
            fn(target, path, meta)
            assert target._version - v == chunks and data_sha256(target) == expected
        measurements = {m: [] for m in functions}
        for rep in range(7):
            order = tuple(functions) if rep % 2 == 0 else tuple(reversed(functions))
            for mode in order:
                target.fill_(0)
                v = target._version
                start = time.perf_counter_ns()
                functions[mode](target, path, meta)
                duration = time.perf_counter_ns() - start
                assert target._version - v == chunks and data_sha256(target) == expected
                measurements[mode].append(duration)
                emit("timing", pair=rep, mode=mode, elapsed_ns=duration, chunks=chunks,
                     payload=path.stat().st_size, restored_sha=expected)
        # Python allocator peak only, separately from timing. Not process RSS.
        peaks = {}
        for mode, fn in functions.items():
            target.fill_(0)
            tracemalloc.start()
            try:
                fn(target, path, meta)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert data_sha256(target) == expected
            peaks[mode] = peak
        med = {mode: statistics.median(v) for mode, v in measurements.items()}
        paired = [100 * (1 - alt / ref) for ref, alt in zip(measurements["stock"], measurements["readinto"])]
        native_after = data_sha256(c.export_runtime_state())
        assert native_after == native_anchor
        emit("benchmark", bank_shape=list(target.shape), bank_dtype=str(target.dtype), chunks=chunks,
             capacity=candidate.buffer_capacity(target), payload=path.stat().st_size,
             median_ns=med, min_paired_time_reduction_percent=min(paired),
             median_paired_time_reduction_percent=statistics.median(paired), python_peak_bytes=peaks,
             native_owner_sha_before=native_anchor, native_owner_sha_after=native_after,
             native_owner_exact=native_after == native_anchor,
             note="warm private restore only; separate tracemalloc Python bytes, not RSS")
    finally:
        c.close()


def main():
    if not __debug__:
        raise RuntimeError("do not run with assertions disabled")
    torch.set_num_threads(1)
    source_pin()
    with tempfile.TemporaryDirectory(prefix="lane-readinto-proof-") as root:
        # Strictly isolate all native preserved corruption artifacts inside
        # this disposable fixture root, including the native cache directories.
        old = tempfile.tempdir
        tempfile.tempdir = root
        try:
            for condition in ("clean_cache", "versioned", "raw_data", "rebind_cache", "corrupt_cache"):
                for mode in ("stock", "readinto"):
                    call_case(mode, condition)
            for mode in ("stock", "readinto"):
                checkpoint_case(mode)
            benchmark(Path(root))
        finally:
            tempfile.tempdir = old
    emit("completion", status="qualified_private_CPU_only")


if __name__ == "__main__":
    main()
