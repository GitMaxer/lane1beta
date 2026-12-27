"""Night Lab #01: distinct native generator streams must not collapse on load."""
import io
import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.cortex.moe_cortex import export_runtime_tree, load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


@pytest.mark.parametrize('selective',[False,True])
def test_native_restore_unaliases_three_independent_generator_owners(selective):
    core = tiny_core(); core.enable_integrated_organism()
    owners = lambda: (core.temporal_generator, core.life.actions.generator, core.spiking_language_loop.generator)
    originals = tuple(g.get_state().clone() for g in owners())
    assert len({id(g) for g in owners()}) == 3
    assert len({data_sha256(s) for s in originals}) == 3
    snapshot = (core.export_language_dynamic_state(include_synapse_matrices=False)
                if selective else core.export_runtime_state())
    before = data_sha256(core.export_runtime_state())
    # Corrupted receiver alias topology: first and last writes must not merge
    # the three independently encoded PRNG streams into a single owner.
    core.life.actions.generator = core.temporal_generator
    core.spiking_language_loop.generator = core.temporal_generator
    if selective: core.load_language_dynamic_state(snapshot)
    else: core.load_runtime_state(snapshot)
    assert len({id(g) for g in owners()}) == 3
    assert all(torch.equal(g.get_state(), s) for g, s in zip(owners(), originals))
    assert data_sha256(core.export_runtime_state()) == before
    expected = [torch.rand(5, generator=torch.Generator().set_state(s)) for s in originals]
    actual = [torch.rand(5, generator=g) for g in owners()]
    assert all(torch.equal(a,b) for a,b in zip(actual,expected))


def test_ordinary_native_restore_preserves_distinct_generator_objects():
    core = tiny_core(); core.enable_integrated_organism()
    originals=(core.temporal_generator, core.life.actions.generator, core.spiking_language_loop.generator)
    snap=core.export_runtime_state()
    core.load_runtime_state(snap)
    assert core.temporal_generator is originals[0]
    assert core.life.actions.generator is originals[1]
    assert core.spiking_language_loop.generator is originals[2]


def test_shared_generator_within_one_export_tree_retains_alias_after_save():
    gen=torch.Generator().manual_seed(7)
    snap=export_runtime_tree({'left':gen,'right':gen})
    assert snap['left'] is snap['right']
    receipt=gen.get_state().clone()
    stream=io.BytesIO();torch.save(snap,stream);stream.seek(0)
    saved=torch.load(stream,weights_only=True)
    assert saved['left'] is saved['right']
    restored=load_runtime_tree({'left':torch.Generator().manual_seed(1),
                                'right':torch.Generator().manual_seed(2)},saved,
                               _reuse_current_tensors=True)
    assert restored['left'] is restored['right']
    assert torch.equal(restored['left'].get_state(),receipt)


from test_trace_first_trainer import tiny


def test_coincidence_native_selective_generator_owners(tiny):
    core = tiny
    # The current native CoincidenceLanguageLoop has its own layout-aware
    # dynamic loader override. It must preserve cross-section RNG admission
    # without bypassing that layout validation.
    owners=lambda:(core.temporal_generator,core.life.actions.generator,core.spiking_language_loop.generator)
    originals=tuple(g.get_state().clone() for g in owners())
    before=data_sha256(core.export_runtime_state())
    snap=core.export_language_dynamic_state(include_synapse_matrices=False)
    core.life.actions.generator=core.temporal_generator
    core.spiking_language_loop.generator=core.temporal_generator
    core.load_language_dynamic_state(snap)
    assert len({id(g) for g in owners()})==3
    assert all(torch.equal(g.get_state(),s) for g,s in zip(owners(),originals))
    assert data_sha256(core.export_runtime_state())==before


def test_shared_generator_ledger_does_not_skip_root_tensor_overlap_preflight():
    # Reversed views share one storage. The existing top-level overlap guard
    # must run even when the caller provides a generator ownership ledger.
    slab=torch.arange(4,dtype=torch.float32)
    live={'left':slab[:2], 'right':slab[2:]}
    snapshot={'left':live['right'], 'right':live['left']}
    result=load_runtime_tree(live,snapshot,_reuse_current_tensors=True,_generator_memo={})
    assert torch.equal(result['left'],torch.tensor([2.,3.]))
    assert torch.equal(result['right'],torch.tensor([0.,1.]))
