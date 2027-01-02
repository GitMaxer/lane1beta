import copy
from types import SimpleNamespace
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from literal_ledger import snapshot,row_fingerprint
from lease import make_lease,filter_native_retrieval,licensed_votes

def bank():
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=5);h=d.episodic
    h.vsa_dht.next_ep_id=17;q=torch.arange(1,65,dtype=torch.float);ec=torch.ones(1,32);dg=torch.zeros(1,96);context=torch.zeros(32)
    for i,targets in enumerate(([7,3,7,50256],[3,7,3,50256])):
        assert d.store_episode(ec,dg,q[None],.1,.1,language_payload={'query':q,'target_ids':targets,'key':str(i),'query_context':context},context=context)
    rec=SimpleNamespace(recalled_episode_ids=[17,18],recall_scores=[.6,1.],predicted_next=q)
    resident,version=snapshot(h);l=make_lease(h,17,version,row_fingerprint(resident[17][1]));assert l
    return d,h,q,rec,l

def raw(d,q,rec,p):
    return d.language_evidence(rec,q,p,return_diagnostics=True,capture_vote_ancestry=True)
def test_native_filter_does_not_create():
    n=dict(top_episode_ids=[18,17],top_scores=[.9,.2],top_shard_hits=[3,1],inspected_records=10)
    r=filter_native_retrieval(n,17);assert r['top_episode_ids']==[17] and r['top_scores']==[.2] and r['top_shard_hits']==[1] and r['inspected_records']==10
    assert filter_native_retrieval(n,99)['top_episode_ids']==[]
def test_lease_positive_actual_sequence():
    d,h,q,rec,l=bank();v,s,diag=licensed_votes(h,l,[],*raw(d,q,rec,[]))
    assert s=='licensed_native_prefix' and set(v)=={7,3,50256} and all(x==[17] for x in diag['vote_owner_episode_ids'].values())
    v1,s1,diag1=licensed_votes(h,l,[7],*raw(d,q,rec,[7]));assert s1=='licensed_native_prefix' and v1[3]>v1[7]
    v2,s2,diag2=licensed_votes(h,l,[7,3,7],*raw(d,q,rec,[7,3,7]));assert s2=='licensed_native_prefix' and set(v2)=={50256}
def test_wrong_prefix_abstains_not_native_recovered():
    d,h,q,rec,l=bank();rv=raw(d,q,rec,[3]);assert rv[0]
    v,s,diag=licensed_votes(h,l,[3],*rv)
    assert not v and s=='unlicensed_trajectory_prefix'
def test_no_native_positive_no_synthetic():
    d,h,q,rec,l=bank();rec.recalled_episode_ids=[18];rec.recall_scores=[1.]
    v,s,diag=licensed_votes(h,l,[],*raw(d,q,rec,[]));assert not v
def test_stale_native_namespace():
    d,h,q,rec,l=bank();r=raw(d,q,rec,[]);h.vsa_dht._evict_episode(17)
    assert licensed_votes(h,l,[],*r)[0]=={}
def test_contested_or_altered_owner_no_vote():
    d,h,q,rec,l=bank();r=raw(d,q,rec,[]);h.episodes[0][5]['key']='altered'
    assert licensed_votes(h,l,[],*r)[0]=={}
def test_native_ancestry_required():
    d,h,q,rec,l=bank();v,s,diag=raw(d,q,rec,[]);diag['vote_owner_episode_ids'][7]=[18]
    assert licensed_votes(h,l,[],v,s,diag)[0]=={}
def test_no_lease_no_vote():
    d,h,q,rec,l=bank();r=raw(d,q,rec,[])
    assert licensed_votes(h,None,[],*r)[0]=={}
