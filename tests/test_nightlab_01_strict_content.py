"""Optional authenticated content guard for native read-only transactions."""
import numpy as np
import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.organism.flat import ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256


def _projector():
    core = tiny_core()
    core.spiking_language_loop.ensure_tokens(list(range(600)))
    bank = core.spiking_language_loop.w_projector  # actual SLL owner
    assert bank.numel() * bank.element_size() >= 1 << 20
    return core, bank


@pytest.mark.parametrize('writer', ['data', 'numpy'])
def test_strict_native_evaluation_repairs_unversioned_writes(writer):
    core, bank = _projector()
    before = data_sha256(core.export_runtime_state())
    initial_version = bank._version
    with pytest.raises(RuntimeError, match='read-only evaluation mutated aliased large tensor'):
        with core.evaluation_context(strict_content=True):
            if writer == 'data':
                bank.data.add_(.25)
            else:
                np.add(bank.detach().numpy(), .25, out=bank.detach().numpy())
            assert bank._version == initial_version
    assert core.spiking_language_loop.w_projector is bank
    assert data_sha256(core.export_runtime_state()) == before


def test_strict_cache_miss_on_unversioned_between_evaluations_change():
    core, bank = _projector()
    with ExternalEvaluationBackupCache() as cache:
        with core.evaluation_context(external_backup_cache=cache, strict_content=True):
            pass
        version = bank._version
        # A new current before-image exists even though version didn't change.
        bank.data.add_(.125)
        assert bank._version == version
        entry_sha = data_sha256(core.export_runtime_state())
        with pytest.raises(RuntimeError, match='read-only evaluation mutated aliased large tensor'):
            with core.evaluation_context(external_backup_cache=cache, strict_content=True):
                bank.add_(.25)
        assert cache.misses == 2 and cache.hits == 0
        assert data_sha256(core.export_runtime_state()) == entry_sha


def test_strict_clean_cache_hit_keeps_same_anchor_and_no_backup_read(monkeypatch):
    from pathlib import Path
    core, bank = _projector()
    before = data_sha256(core.export_runtime_state())
    with ExternalEvaluationBackupCache() as cache:
        with core.evaluation_context(external_backup_cache=cache, strict_content=True):
            pass
        _, path, *_ = cache._entry
        original = Path.open
        def no_backup_read(self, *args, **kwargs):
            if self == path: raise AssertionError('Clean cache hit must not read disk image')
            return original(self, *args, **kwargs)
        with monkeypatch.context() as m:
            m.setattr(Path, 'open', no_backup_read)
            with core.evaluation_context(external_backup_cache=cache, strict_content=True):
                pass
        assert cache.hits == 1 and cache.misses == 1
    assert data_sha256(core.export_runtime_state()) == before


def test_strict_flag_has_explicit_boolean_contract():
    core, _ = _projector()
    before = data_sha256(core.export_runtime_state())
    with pytest.raises(TypeError,match='strict_content'):
        with core.evaluation_context(strict_content='false'):
            pass
    assert data_sha256(core.export_runtime_state()) == before


def test_strict_unversioned_write_with_corrupt_authenticated_disk_image():
    from pathlib import Path
    import shutil
    core, bank = _projector()
    path = None
    mutated = None
    cache = ExternalEvaluationBackupCache()
    try:
        with core.evaluation_context(external_backup_cache=cache, strict_content=True):
            pass
        _, path, records, *_ = cache._entry
        with path.open('r+b') as stream:
            stream.seek(records[id(bank)]['offset'])
            value = stream.read(1)
            stream.seek(records[id(bank)]['offset'])
            stream.write(bytes([value[0] ^ 1]))
        with pytest.raises(RuntimeError, match='source repair failed.*before-image digest mismatch'):
            with core.evaluation_context(external_backup_cache=cache, strict_content=True):
                bank.data.add_(.2)
                mutated = data_sha256(bank)
        assert data_sha256(bank) == mutated
        assert core._evaluation_restore_failed['large_tensor_sources_repaired'] is False
        assert Path(core._evaluation_rollback_artifact) == path and path.is_file()
        assert cache._entry is None and not cache._active
    finally:
        cache.close()
        if path is not None and path.is_file(): shutil.rmtree(path.parent)
