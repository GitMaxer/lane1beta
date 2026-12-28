import torch,pytest,hashlib
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive.resource_owner_checkpoint import capture
from tools.probes.deep_research.owner_archive.durable_owner_history import pack,DurableOwnerHistoryReader
def test_durable_full_and_split_file_restore_exact_future(tmp_path):
    a=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7);a.externally_clocked=True;a.learning_enabled=False
    x=torch.rand(8,generator=torch.Generator().manual_seed(7));scope="a"*64;zs=[]
    for i in range(3):
        a.advance_time(.1,s_pre=x,decay_weights=False,plasticity_enabled=False);zs.append(capture(a,scope))
    for split in (False,True):
        b=pack(zs,scope,split=split);digest=hashlib.sha256(b).hexdigest();p=tmp_path/f"{split}.bin";p.write_bytes(b)
        for j in (2,0,1,2):
            r=DurableOwnerHistoryReader.from_file(p,scope,digest);assert data_sha256(r.frame(j))==zs[j].full_sha256
        with pytest.raises(ValueError):DurableOwnerHistoryReader.from_file(p,"b"*64,digest)
        with pytest.raises(ValueError):DurableOwnerHistoryReader.from_file(p,scope,"b"*64)
        with pytest.raises(ValueError):DurableOwnerHistoryReader.from_file(p,scope,digest,max_bytes=len(b)-1)
        with pytest.raises(ValueError):DurableOwnerHistoryReader.from_file(p,scope,digest,max_frames=2)
        with pytest.raises(ValueError):DurableOwnerHistoryReader.from_file(p,scope,digest,max_meta=10)
        receiver=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7);load_runtime_tree(receiver,r.frame(2),_reuse_current_tensors=True,_remove_missing_attributes=True)
        a2=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7);load_runtime_tree(a2,export_runtime_tree(a),_reuse_current_tensors=True,_remove_missing_attributes=True)
        for s in (receiver,a2):s.advance_time(.1,s_pre=x,decay_weights=False,plasticity_enabled=False)
        assert data_sha256(export_runtime_tree(receiver))==data_sha256(export_runtime_tree(a2))
        p.write_bytes(b[:-1])
        with pytest.raises(ValueError):DurableOwnerHistoryReader.from_file(p,scope,digest)
    with pytest.raises(ValueError):pack(zs,scope,max_bytes=40)

def test_atomic_immutable_publication_is_idempotent_and_refuses_collision(tmp_path):
    from tools.probes.deep_research.owner_archive.durable_owner_history import publish_atomic
    p=tmp_path/"archive";b=b"some data";h=hashlib.sha256(b).hexdigest()
    assert publish_atomic(p,b,h)==h and p.read_bytes()==b
    assert publish_atomic(p,b,h)==h
    new=b"different"
    with pytest.raises(ValueError):publish_atomic(p,new,hashlib.sha256(new).hexdigest())
    assert p.read_bytes()==b and list(tmp_path.iterdir())==[p]
    with pytest.raises(ValueError):publish_atomic(tmp_path/"missing",new,h)
    assert not (tmp_path/"missing").exists()
