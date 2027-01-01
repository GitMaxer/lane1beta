import torch,pytest
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive.owner_source_identity import runtime_source_sha256
from tools.probes.deep_research.owner_archive.resource_owner_checkpoint import capture,restore_into
from tools.probes.deep_research.owner_archive.owner_restore_contract import bind_owner_restore,tensor_layout_sha256
def test_exact_native_owner_and_future_clock():
    a=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7);b=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7)
    for s in (a,b):s.externally_clocked=True;s.learning_enabled=False
    x=torch.rand(8,generator=torch.Generator().manual_seed(7));a.advance_time(1.,s_pre=x,decay_weights=False,plasticity_enabled=False)
    z=capture(a,"a"*64);before=data_sha256(export_runtime_tree(b))
    with pytest.raises(ValueError):restore_into(b,z,"b"*64,z.receipt_sha256)
    assert data_sha256(export_runtime_tree(b))==before
    binding=bind_owner_restore(b,expected_head_sha256=before,scope=z.scope,artifact_sha256=z.receipt_sha256,expected_runtime_source_sha256=runtime_source_sha256(),source_layout_sha256=tensor_layout_sha256(export_runtime_tree(a)))
    restore_into(b,z,"a"*64,z.receipt_sha256,binding=binding)
    assert data_sha256(export_runtime_tree(b))==data_sha256(export_runtime_tree(a))
    for s in (a,b):s.advance_time(.1,s_pre=x,decay_weights=False,plasticity_enabled=False)
    assert data_sha256(export_runtime_tree(b))==data_sha256(export_runtime_tree(a))
