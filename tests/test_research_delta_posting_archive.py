import hashlib,torch,pytest
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.research.delta_posting_dht import DeltaPostingDHT
from ziwago.research.delta_posting_archive import pack_archive,restore_archive

def test_archive_exact_restore_and_full_content_admission():
    owner=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=12);h=owner.episodic;d=h.vsa_dht;d.shard_capacity=9
    g=torch.Generator().manual_seed(7);qs=[]
    def add():
        u=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False)
        assert h.store_episode(u.ec,u.dg,u.ca3,error=.3,uncertainty=.3,context=h._context_ema)
        qs.append(h.modality_codes(u.ec,u.dg,u.ca3,context=h._context_ema))
    for _ in range(9):add()
    ix=DeltaPostingDHT(d,hybrid=True,reuse_immutable_receipt=True);snap=export_runtime_tree(owner);base=ix.retrieve_window(qs);blob=pack_archive(ix);sha=hashlib.sha256(blob).hexdigest()
    a=restore_archive(d,blob,sha);assert a.retrieve_window(qs)==base
    assert pack_archive(ix,reuse_immutable_receipt=True)==blob
    fast=restore_archive(d,blob,sha,reuse_immutable_receipt=True);assert fast.retrieve_window(qs)==base
    with pytest.raises(ValueError):restore_archive(d,blob+b"x",sha)
    k=next(iter(ix.posts[0]));kind,v=ix.posts[0][k];v.fill(0)
    with pytest.raises(ValueError):pack_archive(ix)
    add()
    with pytest.raises(ValueError):restore_archive(d,blob,sha)
    load_runtime_tree(owner,snap,_reuse_current_tensors=True,_remove_missing_attributes=True);d=owner.episodic.vsa_dht
    a=restore_archive(d,blob,sha);assert a.retrieve_window(qs[:-1])==base
