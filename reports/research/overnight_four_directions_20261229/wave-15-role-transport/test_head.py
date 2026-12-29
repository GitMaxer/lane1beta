from types import SimpleNamespace
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from head import head_votes

def bank():
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=5);h=d.episodic
    h.vsa_dht.next_ep_id=17;q=torch.arange(1,65,dtype=torch.float);ec=torch.ones(1,32);dg=torch.zeros(1,96)
    for i,targets in enumerate(([7,3,50256],[8,4,50256])):
        assert d.store_episode(ec,dg,q[None],.1,.1,language_payload={'query':q,'target_ids':targets,'key':str(i)})
    r=SimpleNamespace(recalled_episode_ids=[17,18],recall_scores=[.6,1.],predicted_next=q)
    return d,h,q,r
def evidence(d,h,q,r,p):
    votes,status,diag=d.language_evidence(r,q,p,return_diagnostics=True,capture_vote_ancestry=True)
    return votes,head_votes(h,p,votes,diag),diag
def test_current_and_horizon_roles_separate():
    d,h,q,r=bank();votes,(head,owners),_=evidence(d,h,q,r,[])
    assert set(votes)=={7,8,3,4,50256}
    assert set(head)=={7,8} and owners=={7:[17],8:[18]}
    assert all(head[t]<=votes[t] for t in head)
def test_exact_prefix_only():
    d,h,q,r=bank();votes,(head,owners),_=evidence(d,h,q,r,[7])
    assert 4 in votes # native recovery exists for second owner, but not exact typed head.
    assert set(head)=={3} and owners=={3:[17]}
def test_eos_is_valid_current_token():
    d,h,q,r=bank();votes,(head,owners),_=evidence(d,h,q,r,[7,3])
    assert head=={50256:votes[50256]} or set(head)=={50256}
    assert owners=={50256:[17]}
def test_no_owner_no_head():
    d,h,q,r=bank();votes,(head,owners),_=evidence(d,h,q,None,[])
    assert votes==head==owners=={}
def test_no_new_vote():
    d,h,q,r=bank();v,(head,owners),diag=evidence(d,h,q,r,[])
    v.pop(7);head,owners=head_votes(h,[],v,diag);assert 7 not in head
def test_wrong_owner_index():
    d,h,q,r=bank();v,_,diag=evidence(d,h,q,r,[])
    diag['episode_comparisons'][0]['episode_idx']=1
    head,owners=head_votes(h,[],v,diag);assert 7 not in head and 8 in head
def test_stale_namespace():
    d,h,q,r=bank();v,_,diag=evidence(d,h,q,r,[])
    h.vsa_dht._evict_episode(17)
    assert head_votes(h,[],v,diag)==({}, {})
