"""Selective cortical snapshots retain voltage query integration state."""

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE


def test_query_preparation_starts_before_first_tick_and_closes_on_exception():
    import pytest
    from types import SimpleNamespace
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Organism
    cortex = SimpleNamespace(capture_query_integration=True,_query_integration={0:"stale"})
    def step(x,**options):
        state = cortex._query_integration
        if not state:
            state[0] = x.clone()
            return SimpleNamespace(active_expert_names=["A"])
        assert torch.equal(state[0],torch.arange(64,dtype=torch.float32))
        raise RuntimeError("motor tick")
    core = SimpleNamespace(moe_cortex=cortex,_single_tick_cortical_step=step,
                           _require_life=lambda:SimpleNamespace(hippo=None))
    with pytest.raises(RuntimeError,match="motor tick"):
        Organism._prepare_language_sequence(core,torch.arange(64,dtype=torch.float32),fast=True)
    assert cortex._query_integration is None


def _small_moe():
    cortex = SparselyGatedCorticalMoE(
        n_columns=2, neurons_per_column=32, n_in=32, seed=20,
    )
    cortex.top_k_active = 1
    for column in cortex.columns:
        column.pyr.cfg.stochastic = False
    return cortex


def _integration(tick, offset):
    return {
        0: {
            "tick": tick,
            "d": torch.tensor([1.0 + offset, 2.0 + offset]),
            "s": torch.tensor([[3.0 + offset]]),
            "a": torch.tensor([4.0 + offset, 5.0 + offset]),
        },
    }


def _assert_integration(cortex, expected):
    actual = cortex._query_integration
    assert actual.keys() == expected.keys()
    assert actual[0]["tick"] == expected[0]["tick"]
    for key in ("d", "s", "a"):
        assert torch.equal(actual[0][key], expected[0][key])


def test_query_integration_none_and_dict_restore_transitions():
    cortex = _small_moe()

    # None -> dict -> None: restoring the absent-state snapshot must clear the
    # branch-local integration dictionary.
    cortex._query_integration = None
    empty = cortex.export_dynamic_state_dict(include_synapse_matrices=False)
    cortex._query_integration = _integration(3, 0.0)
    cortex.load_dynamic_state_dict(empty)
    assert cortex._query_integration is None

    # dict -> None -> dict: restore nested tensors and scalar tick exactly.
    expected = _integration(3, 0.0)
    cortex._query_integration = expected
    populated = cortex.export_dynamic_state_dict(include_synapse_matrices=False)
    cortex._query_integration = None
    cortex.load_dynamic_state_dict(populated)
    _assert_integration(cortex, expected)


def test_query_integration_branch_snapshots_are_isolated():
    cortex = _small_moe()
    parent_value = _integration(3, 0.0)
    cortex._query_integration = parent_value
    parent = cortex.export_dynamic_state_dict(include_synapse_matrices=False)

    branch_a_value = _integration(7, 10.0)
    cortex._query_integration = branch_a_value
    branch_a = cortex.export_dynamic_state_dict(include_synapse_matrices=False)
    branch_a_value = _integration(7, 10.0)

    cortex.load_dynamic_state_dict(parent)
    branch_b_value = _integration(11, 20.0)
    cortex._query_integration = branch_b_value
    branch_b = cortex.export_dynamic_state_dict(include_synapse_matrices=False)
    branch_b_value = _integration(11, 20.0)

    cortex.load_dynamic_state_dict(branch_a)
    _assert_integration(cortex, branch_a_value)
    # Mutating the restored live branch must not mutate its saved snapshot.
    cortex._query_integration[0]["tick"] = 99
    cortex._query_integration[0]["d"].fill_(-1)

    cortex.load_dynamic_state_dict(branch_b)
    _assert_integration(cortex, branch_b_value)

    # The first branch remains independently restorable after branch B and the
    # subsequent in-place mutation of branch A's restored tensors.
    cortex.load_dynamic_state_dict(branch_a)
    _assert_integration(cortex, branch_a_value)
