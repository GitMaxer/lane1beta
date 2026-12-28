import pytest
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_chronological_replay import ReplayPolicy,resident_chains,chronological_windows,chronological_replay_trial

def record(f,i,tick):
    return dict(source_sha256='0'*64,trajectory_id=f,step=i,tick=tick,previous_tick=tick-1 if i else None)

def test_interleaved_storage_chain_and_missing_singleton():
    r=[record('a',0,0),record('b',0,10),record('a',1,1),record('b',1,11),None]
    c=resident_chains(r);assert c[0]==((0,2),0) and c[3]==((1,3),1) and c[4]==((4,),0)
    w=chronological_windows(r,torch.ones(5),2,'forward')
    assert w[0]==(1,[0,2]) and w[4]==(1,[4])

def test_conflicting_chronology_no_fabricated_edges():
    r=[record('a',0,0),record('a',1,1),record('a',2,5)]
    assert resident_chains(r)[0]==((0,),0)

def owner():
    h=Hippocampus(HippocampusCfg(n_ec=8,n_dg=16,n_ca3=32,n_replay_batch=2),seed=1)
    for i in range(2):
        for j in range(2):
            x=torch.zeros(32);x[j*8+i*2:j*8+i*2+4]=1
            h.store_episode(torch.ones(8),torch.ones(16),x,1.,.1,chronology=record(str(j),i,10*j+i))
    return h

def test_actual_native_sleep_writes_proven_edge():
    h=owner()
    with chronological_replay_trial(h,ReplayPolicy(),disposable=True) as rows:
        meta={};r=h.sleep_cycle(cortical_write=lambda e,g:None,adenosine=1.,ach=.1,rem=False,transition_policy='provenance_only',transition_report=meta)
    assert r['swr_gate_open'] and len(r['replayed'])==2 and meta['accepted']==1 and meta['skipped']==0
    assert torch.count_nonzero(h.w_ca3_seq)>0 and rows[0]['indices']==r['replayed']

def test_utility_requires_provenance_scope():
    h=owner()
    with chronological_replay_trial(h,ReplayPolicy('utility'),disposable=True):
        with pytest.raises(RuntimeError):h.swr_replay(transition_policy='legacy')

def test_read_only_replay_refused():
    h=owner()
    with chronological_replay_trial(h,ReplayPolicy(),disposable=True):
        with pytest.raises(RuntimeError):h.swr_replay(learn=False,transition_policy='provenance_only')


def test_unattested_native_singleton_does_not_make_edge():
    h=Hippocampus(HippocampusCfg(n_ec=8,n_dg=16,n_ca3=32,n_replay_batch=4),seed=1)
    x=torch.zeros(32);x[:8]=1
    h.store_episode(torch.ones(8),torch.ones(16),x,1.,.1,chronology=record('a',0,0))
    h.store_episode(torch.ones(8),torch.ones(16),x,1.,.1,chronology=record('a',2,2))
    report={}
    with chronological_replay_trial(h,ReplayPolicy('utility'),disposable=True) as rows:
        result=h.sleep_cycle(cortical_write=lambda e,g:None,adenosine=1.,ach=.1,rem=False,transition_policy='provenance_only',transition_report=report)
    assert len(result['replayed'])==1 and report['accepted']==0 and not torch.count_nonzero(h.w_ca3_seq)
    assert rows[0]['observed_need']==[0.,0.]
