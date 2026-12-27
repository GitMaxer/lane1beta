"""Owner isolation for GlobalWorkspace outputs, no dynamics changes."""
import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.config import WorkspaceCfg
from ziwago.consciousness.workspace import GlobalWorkspace
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256


def digest(owner):
    return data_sha256(export_runtime_tree(owner))


@pytest.mark.parametrize("kind", ["signal","zero","empty"])
def test_workspace_coherence_receipt_is_not_owner_alias(kind):
    gw = GlobalWorkspace(WorkspaceCfg(n_slots=2,d_gw=8))
    gw.compete([torch.ones(8)],ne=.5)
    candidates = {"signal":[torch.ones(8),torch.arange(8.)],
                  "zero":[torch.zeros(8)],"empty":[]}[kind]
    out = gw.compete(candidates,ne=.5)
    expected = list(gw.last_coherence)
    before = digest(gw)
    assert out.coherence_weights == expected
    out.coherence_weights.append(99.)
    assert gw.last_coherence == expected
    assert digest(gw)==before


def configured(seed=19):
    torch.manual_seed(seed)
    c=tiny_core()
    c.enable_integrated_organism(config=IntegrationConfig(
        ticks_per_token=1, dual_hippocampus_enabled=False))
    return c


def test_native_workspace_receipt_isolated_from_live_owner():
    c=configured()
    c.life.present(c,torch.ones(64))
    gw=c.son_column.gw
    out=c.son_column.organism_reflection["gw"]
    assert c.chemistry.tick==1
    expected=list(gw.last_coherence)
    before=digest(gw)
    out.coherence_weights[0]=99.
    assert gw.last_coherence==expected
    assert digest(gw)==before


def test_integrated_public_workspace_telemetry_does_not_mutate_runtime():
    c=configured()
    c.life.present(c,torch.ones(64))
    receipt=c.life.telemetry(c)["global_workspace"]
    assert receipt["energy_consumer_points"]==[]
    before=data_sha256(c.export_runtime_state())
    receipt["energy_consumer_points"].append("fabricated_consumer")
    assert c.son_column.gw.telemetry["energy_consumer_points"]==[]
    assert c.life.telemetry(c)["global_workspace"]["energy_consumer_points"]==[]
    assert data_sha256(c.export_runtime_state())==before
