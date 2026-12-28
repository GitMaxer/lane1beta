import torch,pytest,hashlib
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive.resource_owner_checkpoint import capture
from tools.probes.deep_research.owner_archive.durable_owner_history import pack,DurableOwnerHistoryReader
from tools.probes.deep_research.owner_archive.streaming_owner_history import StreamingOwnerHistory,LiveOwnerArchiveSession
def test_streaming_exact_batch_bytes_and_transactional_budget(tmp_path):
    a=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7);a.externally_clocked=True;a.learning_enabled=False
    b=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7)
    x=torch.rand(8,generator=torch.Generator().manual_seed(7));scope="a"*64;zs=[]
    for i in range(4):
        a.advance_time(.1,s_pre=x,decay_weights=False,plasticity_enabled=False);zs.append(capture(a,scope))
    for split in (False,True):
        s=StreamingOwnerHistory(scope,split=split,max_delta_depth=3)
        for z in zs:s.append(z)
        assert s.pack()==pack(zs,scope,split=split,max_delta_depth=3)
        old=s.pack()
        with pytest.raises(ValueError):s.append(capture(a,"b"*64))
        assert s.pack()==old
        s.max_bytes=len(old)
        with pytest.raises(ValueError):s.append(zs[-1])
        assert s.pack()==old
        r=DurableOwnerHistoryReader(old,scope,hashlib.sha256(old).hexdigest())
        assert data_sha256(r.frame(3))==zs[-1].full_sha256
    session=LiveOwnerArchiveSession(a,"run-1",max_delta_depth=3);session.append(a)
    with pytest.raises(ValueError):session.append(b)
    p=tmp_path/"archive";receipt=session.publish(p)
    r=DurableOwnerHistoryReader.from_file(p,receipt["scope"],receipt["archive_sha256"])
    assert data_sha256(r.frame(0))==data_sha256(export_runtime_tree(a))

def test_streaming_bound_mode_equivalent_exact_bytes_and_near_cap_refusal():
    a=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7);a.externally_clocked=True;a.learning_enabled=False
    x=torch.rand(8,generator=torch.Generator().manual_seed(7));scope="a"*64;zs=[]
    for i in range(3):
        a.advance_time(.1,s_pre=x,decay_weights=False,plasticity_enabled=False);zs.append(capture(a,scope))
    for split in (False,True):
        s=StreamingOwnerHistory(scope,split=split,max_delta_depth=3,exact_receipt_each_append=False)
        for z in zs:
            r=s.append(z);assert r["serialized_bytes_upper_bound"]>=len(s.pack()) and r["archive_sha256"] is None
        b=s.pack()
        t=StreamingOwnerHistory(scope,split=split,max_delta_depth=3,max_bytes=len(b),exact_receipt_each_append=False)
        for z in zs:t.append(z)
        assert t.pack()==b
        with pytest.raises(ValueError):t.append(zs[-1])
        assert t.pack()==b
