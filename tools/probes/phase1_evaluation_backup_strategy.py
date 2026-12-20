#!/usr/bin/env python3
"""Measure an in-memory rollback prototype against evaluation disk backup.

The probe intentionally mutates one durable weight inside evaluation. The
production context must detect the write and abort; patched backup helpers use
RAM only to measure whether a memory-backed rollback could preserve that
contract at lower latency. Run through tools/limited_run.py.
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
    try:
        from ziwago_assistant import ZiwagoBiologicalSNNAssistant
        import ziwago.organism.flat as flat_module

        assistant = ZiwagoBiologicalSNNAssistant(
            root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
            seed=20261206, auto_load_checkpoint=False, runtime_version=20,
        )
        core = assistant.organism
        weight = core.moe_cortex.columns[0].w_ff.w_slow
        version_probe: dict[int, tuple[torch.Tensor, int]] = {}
        version_probe_snapshot = core.export_runtime_state(
            reuse_tensors=True, versions=version_probe)
        target_weight_is_versioned = id(weight) in version_probe
        del version_probe_snapshot, version_probe

        # A known-large runtime sentinel gives the probe a deterministic write
        # target even if a future checkpoint schema changes synapse ownership.
        core.evaluation_diagnostic_weight = torch.zeros(512, 512)
        diagnostic_weight = core.evaluation_diagnostic_weight
        before = diagnostic_weight.clone()
        backup_payload_bytes = 0
        cloned_storage_count = 0
        diagnostic_is_versioned = False
        memory_backups: dict[int, dict[str, torch.Tensor]] = {}

        def clone_backups(versions, _path):
            nonlocal backup_payload_bytes, cloned_storage_count, diagnostic_is_versioned
            diagnostic_is_versioned = id(diagnostic_weight) in versions
            result = {}
            for tensor_id, (tensor, _version) in versions.items():
                clone = tensor.detach().clone(memory_format=torch.preserve_format)
                backup_payload_bytes += int(clone.numel() * clone.element_size())
                result[tensor_id] = {"clone": clone}
            cloned_storage_count = len(result)
            memory_backups.update(result)
            return result

        def restore_from_memory(tensor, _path, backup):
            tensor.copy_(backup["clone"])

        detected_error = None
        mutation_was_visible = False
        started = time.perf_counter()
        with patch.object(flat_module, "_write_runtime_tensor_backups", clone_backups), \
             patch.object(flat_module, "_restore_runtime_tensor_backup", restore_from_memory):
            try:
                with core.evaluation_context():
                    diagnostic_weight.add_(1.0)
                    mutation_was_visible = not torch.equal(diagnostic_weight, before)
            except RuntimeError as exc:
                detected_error = str(exc)
        elapsed = time.perf_counter() - started
        restored = torch.equal(core.evaluation_diagnostic_weight, before)
        memory_backups.clear()

        print(json.dumps({
            "stage": "in_memory_eval_rollback_probe",
            "loaded_checkpoint": bool(assistant.loaded_checkpoint_info),
            "seed": 20261206,
            "durable_w_slow_shape": list(weight.shape),
            "durable_w_slow_bytes": int(weight.numel() * weight.element_size()),
            "durable_w_slow_is_version_tracked": target_weight_is_versioned,
            "diagnostic_target_is_version_tracked": diagnostic_is_versioned,
            "forced_versioned_tensor_write_detected": bool(
                detected_error and "mutated" in detected_error),
            "forced_mutation_was_visible_inside_context": mutation_was_visible,
            "rollback_restored_target": restored,
            "runtime_error": detected_error,
            "versioned_storage_count": cloned_storage_count,
            "in_memory_backup_mib": round(backup_payload_bytes / 2**20, 2),
            "evaluation_seconds": round(elapsed, 3),
            "peak_rss_gb": round(peak["rss_gb"], 3),
            "peak_uss_gb": round(peak["uss_gb"], 3),
        }, ensure_ascii=False, indent=2), flush=True)
        return 0 if restored and diagnostic_is_versioned and detected_error else 1
    finally:
        stop.set()
        monitor_thread.join(timeout=1.0)


if __name__ == "__main__":
    raise SystemExit(main())
