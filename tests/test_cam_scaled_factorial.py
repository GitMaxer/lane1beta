"""Scaled native geometry preflight without a full language benchmark."""
import torch
from tools.probes.cam_native_phase66 import build_scaled
def test_actual_scaled_native_physical_tick():
    c,_=build_scaled(449)
    assert c.moe_cortex.n_columns==4 and c.moe_cortex.neurons_per_column==256 and c.chemistry.n_zones==4
    start=int(c.chemistry.tick)
    c.learning_enabled=False;c.life.learning_enabled=False
    out=c.life.tick(c,torch.zeros(c.moe_cortex.n_in))
    assert int(c.chemistry.tick)==start+1 and out.combined_spikes.shape[-1]==256 and len(out.active_expert_ids)==2
