#!/usr/bin/env python3
"""Measure current no-checkpoint construction and runtime snapshot costs.

This is a cost baseline only. A fresh, untrained organism is not a valid
quality/generation baseline. Run through tools/limited_run.py.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def tensor_bytes(
    value,
    seen_storages: set[tuple[str, int, int]] | None = None,
    seen_containers: set[int] | None = None,
) -> int:
    """Count unique tensor storage payloads in exported runtime structures."""
    import torch

    if seen_storages is None:
        seen_storages = set()
    if seen_containers is None:
        seen_containers = set()
    if isinstance(value, torch.Tensor):
        storage = value.untyped_storage()
        identity = (str(value.device), int(storage.data_ptr()), int(storage.nbytes()))
        if identity in seen_storages:
            return 0
        seen_storages.add(identity)
        return int(storage.nbytes())
    if isinstance(value, dict):
        identity = id(value)
        if identity in seen_containers:
            return 0
        seen_containers.add(identity)
        return sum(tensor_bytes(child, seen_storages, seen_containers)
                   for child in value.values())
    if isinstance(value, (list, tuple, set)):
        identity = id(value)
        if identity in seen_containers:
            return 0
        seen_containers.add(identity)
        return sum(tensor_bytes(child, seen_storages, seen_containers)
                   for child in value)
    return 0


def main() -> int:
    import psutil
    import torch

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    torch.set_num_threads(4)
    process = psutil.Process()
    peak = {"rss_gb": 0.0, "uss_gb": 0.0}
    stop = threading.Event()

    def monitor() -> None:
        while not stop.is_set():
            try:
                info = process.memory_full_info()
                peak["rss_gb"] = max(peak["rss_gb"], info.rss / 1e9)
                peak["uss_gb"] = max(peak["uss_gb"], info.uss / 1e9)
            except (psutil.Error, OSError):
                pass
            stop.wait(0.05)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    started = time.perf_counter()
    assistant = None
    try:
        import ziwago.organism.flat as flat_module
        from ziwago_assistant import ZiwagoBiologicalSNNAssistant

        assistant = ZiwagoBiologicalSNNAssistant(
            root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
            seed=20261206, auto_load_checkpoint=False, runtime_version=20,
        )
        core = assistant.organism
        init_seconds = time.perf_counter() - started

        t0 = time.perf_counter()
        shared = core.export_language_dynamic_state(include_synapse_matrices=False)
        shared_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        branch = core.fork_language_branch_state(shared)
        fork_seconds = time.perf_counter() - t0
        shared_bytes = tensor_bytes(shared)
        branch_bytes = tensor_bytes(branch)

        t0 = time.perf_counter()
        core.load_language_branch_state(branch)
        branch_restore_seconds = time.perf_counter() - t0

        versioned: dict[int, tuple[torch.Tensor, int]] = {}
        t0 = time.perf_counter()
        runtime_snapshot = core.export_runtime_state(
            reuse_tensors=True, versions=versioned)
        runtime_snapshot_seconds = time.perf_counter() - t0
        protected_bytes = sum(
            int(tensor.numel() * tensor.element_size())
            for tensor, _version in versioned.values()
        )
        runtime_snapshot_bytes = tensor_bytes(runtime_snapshot)
        del runtime_snapshot

        disk_timing = {"snapshot_export_seconds": [], "runtime_restore_seconds": [],
                       "tensor_backup_seconds": []}
        original_export = core.export_runtime_state
        original_load = core.load_runtime_state
        original_disk_writer = flat_module._write_runtime_tensor_backups

        def timed_export(*args, **kwargs):
            started_at = time.perf_counter()
            result = original_export(*args, **kwargs)
            disk_timing["snapshot_export_seconds"].append(
                time.perf_counter() - started_at)
            return result

        def timed_load(*args, **kwargs):
            started_at = time.perf_counter()
            result = original_load(*args, **kwargs)
            disk_timing["runtime_restore_seconds"].append(
                time.perf_counter() - started_at)
            return result

        def timed_disk_backup(*args, **kwargs):
            started_at = time.perf_counter()
            result = original_disk_writer(*args, **kwargs)
            disk_timing["tensor_backup_seconds"].append(
                time.perf_counter() - started_at)
            return result

        t0 = time.perf_counter()
        with patch.object(core, "export_runtime_state", timed_export), \
             patch.object(core, "load_runtime_state", timed_load), \
             patch.object(flat_module, "_write_runtime_tensor_backups", timed_disk_backup):
            with core.evaluation_context():
                pass
        empty_evaluation_seconds = time.perf_counter() - t0

        memory_backup_payload_bytes = 0
        memory_backup_count = 0
        memory_timing = {"snapshot_export_seconds": [], "runtime_restore_seconds": []}
        original_disk_writer = flat_module._write_runtime_tensor_backups

        def clone_backups(versions, _path):
            nonlocal memory_backup_payload_bytes, memory_backup_count
            backups = {}
            for tensor_id, (tensor, _version) in versions.items():
                clone = tensor.detach().clone(memory_format=torch.preserve_format)
                memory_backup_payload_bytes += int(clone.numel() * clone.element_size())
                backups[tensor_id] = {"clone": clone}
            memory_backup_count = len(backups)
            return backups

        def restore_from_memory(tensor, _path, backup):
            tensor.copy_(backup["clone"])

        def memory_timed_export(*args, **kwargs):
            started_at = time.perf_counter()
            result = original_export(*args, **kwargs)
            memory_timing["snapshot_export_seconds"].append(
                time.perf_counter() - started_at)
            return result

        def memory_timed_load(*args, **kwargs):
            started_at = time.perf_counter()
            result = original_load(*args, **kwargs)
            memory_timing["runtime_restore_seconds"].append(
                time.perf_counter() - started_at)
            return result

        t0 = time.perf_counter()
        with patch.object(core, "export_runtime_state", memory_timed_export), \
             patch.object(core, "load_runtime_state", memory_timed_load), \
             patch.object(flat_module, "_write_runtime_tensor_backups", clone_backups), \
             patch.object(flat_module, "_restore_runtime_tensor_backup", restore_from_memory):
            with core.evaluation_context():
                pass
        memory_evaluation_seconds = time.perf_counter() - t0

        print(json.dumps({
            "stage": "runtime_cost_baseline",
            "quality_baseline": False,
            "reason": "fresh untrained organism; no checkpoint loaded",
            "loaded_checkpoint": bool(assistant.loaded_checkpoint_info),
            "runtime_version": 20,
            "seed": 20261206,
            "torch_version": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
            "construction_seconds": round(init_seconds, 3),
            "branch_shared_export_seconds": round(shared_seconds, 3),
            "branch_fork_overlay_seconds": round(fork_seconds, 3),
            "branch_restore_seconds": round(branch_restore_seconds, 3),
            "branch_shared_unique_tensor_mib": round(shared_bytes / 2**20, 2),
            "branch_fork_unique_tensor_mib": round(branch_bytes / 2**20, 2),
            "runtime_snapshot_export_seconds": round(runtime_snapshot_seconds, 3),
            "runtime_snapshot_unique_tensor_mib": round(runtime_snapshot_bytes / 2**20, 2),
            "evaluation_versioned_tensor_count": len(versioned),
            "evaluation_backup_payload_mib": round(protected_bytes / 2**20, 2),
            "empty_evaluation_context_seconds": round(empty_evaluation_seconds, 3),
            "disk_snapshot_export_seconds": [round(x, 3) for x in disk_timing["snapshot_export_seconds"]],
            "disk_tensor_backup_seconds": [round(x, 3) for x in disk_timing["tensor_backup_seconds"]],
            "disk_runtime_restore_seconds": [round(x, 3) for x in disk_timing["runtime_restore_seconds"]],
            "memory_backup_count": memory_backup_count,
            "memory_backup_payload_mib": round(memory_backup_payload_bytes / 2**20, 2),
            "empty_memory_evaluation_context_seconds": round(memory_evaluation_seconds, 3),
            "memory_snapshot_export_seconds": [round(x, 3) for x in memory_timing["snapshot_export_seconds"]],
            "memory_runtime_restore_seconds": [round(x, 3) for x in memory_timing["runtime_restore_seconds"]],
            "peak_rss_gb": round(peak["rss_gb"], 3),
            "peak_uss_gb": round(peak["uss_gb"], 3),
        }, ensure_ascii=False, indent=2), flush=True)
        return 0
    finally:
        stop.set()
        monitor_thread.join(timeout=1.0)


if __name__ == "__main__":
    raise SystemExit(main())
