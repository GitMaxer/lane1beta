"""Authenticated disk anchors for native CPU rollback; no G3 required."""
from pathlib import Path
import shutil
from unittest.mock import patch

import pytest
import torch

from test_v19_spiking_language import tiny_core
import ziwago.organism.flat as flat
from ziwago.organism.trainer_handoff import data_sha256


def _corrupt_same_length(path, offset):
    size = path.stat().st_size
    with path.open("r+b") as stream:
        stream.seek(offset)
        original = stream.read(4)
        stream.seek(offset)
        # Flip a bit in the raw bytes, keeping file length and geometry.
        stream.write(bytes([original[0] ^ 1]) + original[1:])
    assert path.stat().st_size == size


@pytest.mark.parametrize("cache_hit", [False, True])
def test_native_projector_corrupt_before_image_never_reports_repaired(cache_hit):
    c = tiny_core()
    c.spiking_language_loop.ensure_tokens(list(range(600)))
    bank = c.spiking_language_loop.w_projector
    assert bank.numel() * bank.element_size() >= 1 << 20
    anchor = data_sha256(c.export_runtime_state())
    original_writer = flat._write_runtime_tensor_backups
    path = None
    cache = flat.ExternalEvaluationBackupCache() if cache_hit else None
    mutated_sha = None
    try:
        if cache_hit:
            with c.evaluation_context(external_backup_cache=cache):
                pass
            _, path, records, *_ = cache._entry
            _corrupt_same_length(path, records[id(bank)]["offset"])
        def writer(versions, target):
            nonlocal path
            metadata = original_writer(versions, target)
            if not cache_hit:
                path = target
                _corrupt_same_length(target, metadata[id(bank)]["offset"])
            return metadata
        with patch.object(flat, "_write_runtime_tensor_backups", side_effect=writer):
            with pytest.raises(RuntimeError, match="source repair failed.*before-image digest mismatch"):
                with c.evaluation_context(external_backup_cache=cache):
                    bank.add_(.5)
                    mutated_sha = data_sha256(bank)
        assert c.spiking_language_loop.w_projector is bank
        assert data_sha256(bank) == mutated_sha  # no corrupt repair write
        assert data_sha256(c.export_runtime_state()) != anchor
        assert c._evaluation_restore_failed["large_tensor_sources_repaired"] is False
        assert c._evaluation_rollback_artifact == str(path)
        assert path.is_file()
        if cache_hit:
            assert cache.hits == 1 and not cache._active and cache._entry is None
    finally:
        if cache is not None:
            cache.close()
        if path is not None and path.is_file():
            shutil.rmtree(path.parent)


def test_native_checkpoint_late_failure_has_corruption_diagnostic():
    c = tiny_core()
    c.spiking_language_loop.ensure_tokens(list(range(600)))
    bank = c.spiking_language_loop.w_projector
    original_writer = flat._write_runtime_tensor_backups
    path = None
    mutated_sha = None
    try:
        def writer(versions, target):
            nonlocal path
            path = target
            metadata = original_writer(versions, target)
            _corrupt_same_length(target, metadata[id(bank)]["offset"])
            return metadata
        with patch.object(flat, "_write_runtime_tensor_backups", side_effect=writer):
            with pytest.raises(RuntimeError, match="rollback was incomplete"):
                with flat._checkpoint_restore_transaction(c):
                    bank.add_(.5)
                    mutated_sha = data_sha256(bank)
                    raise RuntimeError("late checkpoint failure")
        info = c._checkpoint_restore_failed
        assert any("before-image digest mismatch" in msg for msg in info["rollback_errors"])
        assert data_sha256(bank) == mutated_sha
        assert Path(info["recovery_artifact"]) == path and path.is_file()
    finally:
        if path is not None and path.is_file():
            shutil.rmtree(path.parent)


@pytest.mark.parametrize("transposed", [False, True])
def test_late_chunk_damage_detected_before_any_destination_write(tmp_path, transposed):
    bank = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    if transposed:
        bank = bank.t()
    path = tmp_path / "before.bin"
    with patch.object(flat, "_EVALUATION_BACKUP_CHUNK_BYTES", 64):
        metadata = flat._write_runtime_tensor_backups({id(bank): (bank, bank._version)}, path)[id(bank)]
        assert len(metadata["chunk_sha256"]) == 4
        _corrupt_same_length(path, path.stat().st_size - 4)
        bank.fill_(-5)
        version = bank._version
        before = data_sha256(bank)
        with pytest.raises(RuntimeError, match="before-image digest mismatch"):
            flat._restore_runtime_tensor_backup(bank, path, metadata)
        assert bank._version == version and data_sha256(bank) == before


def test_unmodified_external_cache_hit_does_not_read_backup():
    c = tiny_core()
    c.spiking_language_loop.ensure_tokens(list(range(600)))
    with flat.ExternalEvaluationBackupCache() as cache:
        before = data_sha256(c.export_runtime_state())
        with c.evaluation_context(external_backup_cache=cache):
            pass
        _, path, *_ = cache._entry
        original = Path.open
        def no_backup_read(self, *args, **kwargs):
            if self == path:
                raise AssertionError("untouched cache hit should not read backup")
            return original(self, *args, **kwargs)
        with patch.object(Path, "open", no_backup_read):
            with c.evaluation_context(external_backup_cache=cache):
                pass
        assert cache.hits == 1 and before == data_sha256(c.export_runtime_state())
