import pytest
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree

def fixture():
    h=Hippocampus(HippocampusCfg(n_ec=16,n_dg=48,n_ca3=64,n_replay_batch=2),seed=5)
    ec=torch.ones(1,h.cfg.n_ec);dg=torch.zeros(1,h.cfg.n_dg)
    a=torch.zeros(1,h.cfg.n_ca3);b=a.clone();a[0,0]=1;b[0,1]=1
    c0={'source_sha256':'a'*64,'trajectory_id':'observed-A','step':0,'tick':12,'previous_tick':None}
    c1={**c0,'step':1,'tick':17,'previous_tick':12}
    return h,ec,dg,a,b,c0,c1

@pytest.mark.parametrize('direction',['forward','reverse'])
def test_proven_observed_adjacency(direction):
    h,ec,dg,a,b,c0,c1=fixture()
    assert h.store_episode(ec,dg,a,.4,.1,chronology=c0)
    assert h.store_episode(ec,dg,b,.6,.1,chronology=c1)
    writes=[];language=[];report={}
    ids=h.swr_replay(lambda _, e:writes.append(e),direction=direction,transition_policy='provenance_only',transition_report=report,language_replay_write=lambda *a:language.append(a))
    expected=torch.zeros_like(h.w_ca3_seq);expected[1,0]=.03
    assert torch.allclose(h.w_ca3_seq,expected)
    assert writes==pytest.approx([.4,.6*.88] if direction=='forward' else [.6,.4*.88])
    assert len(ids)==2 and not language
    assert report=={'policy':'provenance_only','eligible':1,'accepted':1,'skipped':0}

@pytest.mark.parametrize('fault',['missing','source','trajectory','gap','wrong_tick','malformed','duplicate'])
def test_unknown_or_unrelated_never_creates_transition(fault):
    h,ec,dg,a,b,c0,c1=fixture()
    assert h.store_episode(ec,dg,a,.4,.1,chronology=c0)
    c1={'missing':None,'source':{**c1,'source_sha256':'b'*64},'trajectory':{**c1,'trajectory_id':'B'},'gap':{**c1,'step':2,'previous_tick':15},'wrong_tick':{**c1,'previous_tick':13},'malformed':c1,'duplicate':c1}[fault]
    assert h.store_episode(ec,dg,b,.6,.1,chronology=c1)
    if fault=='malformed':h.episodes[1][6]['previous_tick']='not int'
    if fault=='duplicate':h.episodes[1][6].update(c0)
    before=h.w_ca3_seq.clone();writes=[];report={}
    h.swr_replay(lambda _,e:writes.append(e),direction='forward',transition_policy='provenance_only',transition_report=report)
    assert torch.equal(h.w_ca3_seq,before)
    assert writes==pytest.approx([.4,.6*.88]) and report['skipped']==1

def test_legacy_and_validation_and_restore():
    h,ec,dg,a,b,c0,c1=fixture()
    with pytest.raises(ValueError):h.store_episode(ec,dg,a,.4,.1,chronology={**c0,'tick':True})
    assert not h.episodes and not h.episode_epochs
    h.store_episode(ec,dg,a,.4,.1,chronology=c0)
    with pytest.raises(ValueError):h.store_episode(ec,dg,b,.6,.1,chronology=c0)
    assert len(h.episodes)==1
    h.store_episode(ec,dg,b,.6,.1,chronology=None)
    assert len(h.episodes[1])==5
    with pytest.raises(ValueError):h.swr_replay(transition_policy='bogus')
    restored=load_runtime_tree(None,export_runtime_tree(h))
    assert restored.episodes[0][6]==c0
    before=restored.w_ca3_seq.clone()
    restored.swr_replay(direction='forward',transition_policy='provenance_only',learn=False)
    assert torch.equal(before,restored.w_ca3_seq)
    restored.swr_replay(direction='forward')  # current default unchanged
    assert restored.w_ca3_seq[1,0].item()==pytest.approx(.03)

def test_strict_replay_pins_transition_source_before_callback():
    h,ec,dg,a,b,c0,c1=fixture()
    h.store_episode(ec,dg,a,.4,.1,chronology=c0)
    h.store_episode(ec,dg,b,.6,.1,chronology=c1)
    n=[]
    def callback(_,err):
        n.append(err)
        if len(n)==1:
            h.episodes.reverse()
            h.episode_epochs.reverse()
            h.episodes[0][2].zero_()  # callbacks cannot relabel pinned CA3
    report={}
    h.swr_replay(callback,direction='forward',transition_policy='provenance_only',transition_report=report)
    assert h.w_ca3_seq[1,0].item()==pytest.approx(.03)
    assert n==pytest.approx([.4,.6*.88]) and report['accepted']==1
