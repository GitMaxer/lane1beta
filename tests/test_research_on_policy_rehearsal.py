import torch,pytest
from ziwago.research.on_policy_rehearsal import eligible_prefix_rows,match_teacher
from types import SimpleNamespace
from tools.probes.deep_research_v_public_roles import inventory
from ziwago.research.native_continual import TrainingCapture

def row(pos,prefix,winner,eventful=True):
    return dict(position=pos,prefix=prefix,winner=winner,eventful=eventful,feature=torch.ones(2) if eventful else None)

def test_wrong_prefix_and_unexecuted_eos_not_labelled():
    rows=[row(0,(),2),row(1,(2,),3)]
    assert eligible_prefix_rows(rows,(1,3))==([0],[],[1])
    assert eligible_prefix_rows([row(0,(),3)],(1,3))==([0],[],[])
    assert eligible_prefix_rows([row(0,(),1),row(1,(1,),3,False)],(1,3))==([0],[1],[])
    with pytest.raises(ValueError):eligible_prefix_rows([row(0,(),2),row(1,(1,),3)],(1,3))

def test_matched_teacher_keeps_own_features_and_labels():
    first=TrainingCapture("c","f","new_train","a"*64,(0,1,2),"c"*64,torch.tensor([[1.,2.],[3.,4.]]),
                          torch.tensor([1,2]),2,6,0)
    second=TrainingCapture("c","f","new_train","b"*64,(0,1,2),"c"*64,torch.tensor([[9.,8.]]),
                           torch.tensor([1]),1,7,0)
    t,p,common=match_teacher(first,[0,1],second,{"kept_positions":[0]})
    assert common==[0] and torch.equal(t.features,first.features[:1]) and torch.equal(p.features,second.features)
    assert t.physical_ticks==6 and p.physical_ticks==7

def test_inventory_pair_balance_with_simple_tokenizer():
    words={}
    def encode(s):
        return [words.setdefault(t,len(words)) for t in s.split()]
    core=SimpleNamespace(eos_token_id=50256,encode_text=encode)
    cases,pairs=inventory(core,11,2,2)
    assert all(len(group)==8 for stage in cases.values() for group in stage)
    assert len(pairs)==16
