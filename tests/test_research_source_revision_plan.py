import torch,pytest
from ziwago.research.source_revision_plan import NativeSourceInventory,bind_observed_row,plan
from ziwago.research.native_continual import TrainingCapture
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
def test_exact_absence_to_known_plan_retracts_only_issued_original_negative():
    vocab=(1,2,3);coords="a"*64;scope="b"*64
    old=NativeSourceInventory(scope,1,"c"*64,(((11,),(1,3),0),))
    cur=NativeSourceInventory(scope,2,"d"*64,(((11,),(1,3),0),((12,),(2,3),1)))
    def cap(key,y):return TrainingCapture(key,key,"old_train","e"*64,vocab,coords,torch.ones((len(y),2)),torch.tensor(y),len(y),len(y),0)
    n=cap("n",[3]);keep=cap("keep",[3]);p=cap("p",[2,3]);w=torch.ones(1,dtype=torch.float64);pw=torch.ones(2,dtype=torch.float64)
    l=WeightedTeacherLedger(vocab,coords,2);l.revise(add=((n,w,receipt(n,w)),(keep,w,receipt(keep,w))),expected_sha256=l.sha256())
    a=bind_observed_row(old,(12,),n,w);b=bind_observed_row(old,(13,),keep,w);c=bind_observed_row(cur,(12,),p,pw)
    kw=dict(scope=scope,expected_original=old.sha256(),expected_current=cur.sha256(),negative_bindings=((a,a.digest()),(b,b.digest())),positive_bindings=((c,c.digest(),p,pw),),ledger=l,expected_ledger=l.sha256(),eos=3)
    r=plan(old,cur,**kw);assert r["retract"]==(("n",receipt(n,w)),) and not r["execution_permitted"]
    assert l.active.keys()=={"n","keep"}
    with pytest.raises(ValueError):plan(old,cur,**dict(kw,expected_current="0"*64))
    with pytest.raises(ValueError):plan(old,cur,**dict(kw,negative_bindings=((a,"0"*64),)))
    conflict=NativeSourceInventory(scope,2,"d"*64,cur.entries+(((12,),(1,3),2),))
    fresh=bind_observed_row(conflict,(12,),p,pw)
    with pytest.raises(ValueError):plan(old,conflict,**dict(kw,expected_current=conflict.sha256(),positive_bindings=((fresh,fresh.digest(),p,pw),)))
