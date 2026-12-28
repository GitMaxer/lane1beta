import torch,pytest
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.resource_owner_checkpoint import capture,restore_into
def test_exact_native_owner_and_future_clock():
    a=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7);b=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7)
    for s in (a,b):s.externally_clocked=True;s.learning_enabled=False
    x=torch.rand(8,generator=torch.Generator().manual_seed(7));a.advance_time(1.,s_pre=x,decay_weights=False,plasticity_enabled=False)
    z=capture(a,"a"*64);before=data_sha256(export_runtime_tree(b))
    with pytest.raises(ValueError):restore_into(b,z,"b"*64,z.receipt_sha256)
    assert data_sha256(export_runtime_tree(b))==before
    restore_into(b,z,"a"*64,z.receipt_sha256)
    assert data_sha256(export_runtime_tree(b))==data_sha256(export_runtime_tree(a))
    for s in (a,b):s.advance_time(.1,s_pre=x,decay_weights=False,plasticity_enabled=False)
    assert data_sha256(export_runtime_tree(b))==data_sha256(export_runtime_tree(a))
