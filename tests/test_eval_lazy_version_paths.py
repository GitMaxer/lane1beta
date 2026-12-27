"""Optimize the native read-only entry path without removing any rollback guard."""
import random

import pytest
import torch

import ziwago.organism.flat as flat
from ziwago.organism.trainer_handoff import data_sha256
from test_v19_spiking_language import tiny_core


def _fixture():
    owner = tiny_core()
    owner.enable_integrated_organism()
    owner.spiking_language_loop.ensure_tokens(list(range(600)))
    bank = owner.spiking_language_loop.w_projector
    assert bank.numel()*bank.element_size() >= 1 << 20
    return owner, bank


def test_first_path_alias_cycle_and_subset_only():
    a,b,c = torch.ones(3),torch.zeros(3),torch.randn(3)
    alias = [a, {'other':b}]
    tree = {'cycle':[], 'first':alias, 'alias':alias, 'last':c, 'duplicate':a}
    tree['cycle'].append(tree)
    assert flat._evaluation_version_paths(tree, (id(a),id(b),id(c))) == {
        id(a):'$runtime.first[0]', id(b):'$runtime.first[1].other', id(c):'$runtime.last'}
    assert flat._evaluation_version_paths(tree, (id(b),)) == {id(b):'$runtime.first[1].other'}
    assert flat._evaluation_version_paths(tree, ()) == {}


@pytest.mark.parametrize('strict', [False, True])
def test_clean_native_ticks_and_nested_eval_do_not_traverse_diagnostic_paths(monkeypatch, strict):
    owner, bank = _fixture()
    anchor = data_sha256(owner.export_runtime_state())
    def forbidden(*args): raise AssertionError('diagnostic paths must not be built on a clean transaction')
    monkeypatch.setattr(flat,'_evaluation_version_paths',forbidden)
    try:
        with flat.ExternalEvaluationBackupCache() as cache:
            for i in range(2):
                before = owner.chemistry.tick
                with owner.evaluation_context(external_backup_cache=cache,strict_content=strict):
                    assert owner.learning_enabled is False
                    out=owner.life.tick(owner,torch.linspace(.01,.5,64),route_lock_ids=[0,1])
                    assert out.combined_spikes.numel()>0
                    assert owner.chemistry.tick==before+1
                    with owner.evaluation_context(strict_content=strict):
                        assert owner.learning_enabled is False
                        random.random(); torch.rand(3)
                    assert owner.chemistry.tick==before+1
                assert owner.chemistry.tick==before
                assert owner.spiking_language_loop.w_projector is bank
                assert data_sha256(owner.export_runtime_state())==anchor
            assert cache.hits==1 and cache.misses==1
        # Ordinary user-code error without an illegal state write still restores
        # the complete runtime and throws the original exception.
        with pytest.raises(LookupError,match='user-code'):
            with owner.evaluation_context(strict_content=strict):
                owner.life.tick(owner,torch.ones(64),route_lock_ids=[0,1])
                raise LookupError('user-code')
        assert data_sha256(owner.export_runtime_state())==anchor
    finally: owner.close()


@pytest.mark.parametrize('writer',['version','strict_data'])
def test_actual_changed_alias_paths_are_lazily_resolved_before_repair(monkeypatch,writer):
    owner,bank = _fixture()
    original=flat._evaluation_version_paths
    calls=[]
    def count(snapshot,ids):
        ids=tuple(ids);calls.append(ids)
        return original(snapshot,ids)
    monkeypatch.setattr(flat,'_evaluation_version_paths',count)
    anchor=data_sha256(owner.export_runtime_state())
    try:
        with pytest.raises(RuntimeError, match=r'\$runtime\.spiking_language_loop\.w_projector') as error:
            with owner.evaluation_context(strict_content=writer=='strict_data'):
                assert not calls
                if writer=='version': bank.add_(.25)
                else: bank.data.add_(.25)
        assert calls==[(id(bank),)]
        assert ('content_sha_mismatch' in str(error.value)) is (writer=='strict_data')
        assert owner.spiking_language_loop.w_projector is bank
        assert data_sha256(owner.export_runtime_state())==anchor
    finally: owner.close()


@pytest.mark.parametrize('error_type',[ValueError,KeyboardInterrupt])
def test_diagnostic_failure_cannot_stop_actual_disk_repair(monkeypatch,error_type):
    owner,bank = _fixture();anchor=data_sha256(owner.export_runtime_state())
    def fail(*args): raise error_type('diagnostic only')
    monkeypatch.setattr(flat,'_evaluation_version_paths',fail)
    try:
        with pytest.raises(RuntimeError,match='disk-backed rollback restored them.*<path unavailable>'):
            with owner.evaluation_context(strict_content=True): bank.add_(.25)
        assert owner.spiking_language_loop.w_projector is bank
        assert data_sha256(owner.export_runtime_state())==anchor
    finally: owner.close()
