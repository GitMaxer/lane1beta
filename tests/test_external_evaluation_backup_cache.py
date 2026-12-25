"""The external optimization must never skip rollback or accept stale versions."""
from pathlib import Path
import shutil
from unittest.mock import patch
import pytest
import torch
from test_v19_spiking_language import tiny_core
from ziwago.organism.flat import ExternalEvaluationBackupCache


def test_cache_exact_repeat_and_mutation_repair():
    core=tiny_core()
    core.evaluation_diagnostic_weight=torch.zeros(512,512)
    with ExternalEvaluationBackupCache() as cache:
        for i in range(2):
            with core.evaluation_context(external_backup_cache=cache):
                assert not core.learning_enabled
                core.seed=100+i
            assert core.seed!=100+i
        assert cache.hits==1 and cache.misses==1
        n=cache.bytes_written
        # A writer mutates and rebinds the owner; cached backup must still
        # restore exact bytes and force the native guard to abort.
        with pytest.raises(RuntimeError,match="disk-backed rollback restored"):
            with core.evaluation_context(external_backup_cache=cache):
                core.evaluation_diagnostic_weight.add_(2)
                core.evaluation_diagnostic_weight=torch.ones(512,512)
        assert not bool(core.evaluation_diagnostic_weight.any())
        with core.evaluation_context(external_backup_cache=cache):
            pass
        assert cache.misses==2 and cache.bytes_written>=2*n
    core.close()


def test_version_and_owner_invalidation():
    a=tiny_core(); b=tiny_core()
    a.evaluation_diagnostic_weight=torch.zeros(512,512)
    b.evaluation_diagnostic_weight=torch.zeros(512,512)
    with ExternalEvaluationBackupCache() as cache:
        with a.evaluation_context(external_backup_cache=cache): pass
        a.evaluation_diagnostic_weight.fill_(3) # authorized change outside replay
        with a.evaluation_context(external_backup_cache=cache): pass
        assert cache.misses==2
        with pytest.raises(ValueError,match="different organism"):
            with b.evaluation_context(external_backup_cache=cache): pass
        with pytest.raises(RuntimeError,match="disk-backed rollback restored"):
            with a.evaluation_context(external_backup_cache=cache):
                a.evaluation_diagnostic_weight.zero_()
        assert bool((a.evaluation_diagnostic_weight==3).all())
    a.close(); b.close()


def test_failure_retains_original_recovery_artifact():
    core=tiny_core(); core.evaluation_diagnostic_weight=torch.zeros(512,512)
    with ExternalEvaluationBackupCache() as cache:
        with core.evaluation_context(external_backup_cache=cache): pass
        with patch.object(core,"load_runtime_state",side_effect=RuntimeError("test rollback failure")):
            with pytest.raises(RuntimeError,match="backup retained"):
                with core.evaluation_context(external_backup_cache=cache):
                    core.evaluation_diagnostic_weight.add_(1)
        artifact=Path(core._evaluation_rollback_artifact)
        assert artifact.is_file()
    assert artifact.is_file() # even after cache closed
    assert not bool(core.evaluation_diagnostic_weight.any())
    shutil.rmtree(artifact.parent)
    del core._evaluation_rollback_artifact
    core.close()
