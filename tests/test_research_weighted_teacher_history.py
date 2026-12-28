import torch,hashlib,pytest
from ziwago.research.native_continual import TrainingCapture
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.weighted_teacher_history import WeightedTeacherHistory,WeightedTeacherHistoryReader
def test_history_exact_original_rows_and_retraction():
    l=WeightedTeacherLedger((0,1,2),"a"*64,4)
    def c(key,y):
        a=TrainingCapture(key,key,"old_train",hashlib.sha256(key.encode()).hexdigest(),l.vocab,l.coordinates,torch.tensor([[1.,0.,.5,0.]]),torch.tensor([y]),1,1,0);w=torch.ones(1,dtype=torch.float64);return a,w,receipt(a,w)
    hist=WeightedTeacherHistory();a=c("a",1);b=c("b",2)
    l.revise(add=(a,),expected_sha256=l.sha256());hist.append(l);s1=l.sha256()
    l.revise(add=(b,),expected_sha256=l.sha256());hist.append(l);s2=l.sha256()
    l.revise(retract=(("a",a[2]),),expected_sha256=l.sha256());hist.append(l);s3=l.sha256()
    blob=hist.pack();h=hashlib.sha256(blob).hexdigest();r=WeightedTeacherHistoryReader(blob,l.vocab,l.coordinates,h)
    assert [r.restore(i).sha256() for i in (0,1,2)]==[s1,s2,s3]
    assert len(hist.rows)==2 and torch.equal(r.restore(2).solve().materialize(),l.solve().materialize())
    # Exact future append and original retraction from restored earlier snapshot.
    earlier=r.restore(0);earlier.revise(add=(b,),expected_sha256=earlier.sha256());assert earlier.sha256()==s2
    earlier.revise(retract=(("a",a[2]),),expected_sha256=earlier.sha256());assert earlier.sha256()==s3
    with pytest.raises(ValueError):WeightedTeacherHistoryReader(blob,l.vocab,l.coordinates,h,max_snapshots=1)
    bounded=WeightedTeacherHistoryReader(blob,l.vocab,l.coordinates,h,max_decoded_bytes=40)
    with pytest.raises(ValueError):bounded.restore(1)
    with pytest.raises(ValueError):hist.append(r.restore(0))
    with pytest.raises(ValueError):WeightedTeacherHistoryReader(blob+b"x",l.vocab,l.coordinates,h)

def test_explicit_owner_scope_required_for_bound_archive():
    l=WeightedTeacherLedger((0,1,2),"a"*64,4)
    c=TrainingCapture("a","a","old_train","b"*64,l.vocab,l.coordinates,torch.tensor([[1.,0.,0.,0.]]),torch.tensor([1]),1,1,0);w=torch.ones(1,dtype=torch.float64)
    l.revise(add=((c,w,receipt(c,w)),),expected_sha256=l.sha256())
    h=WeightedTeacherHistory(owner_scope_sha256="c"*64);h.append(l);blob=h.pack();digest=hashlib.sha256(blob).hexdigest()
    assert WeightedTeacherHistoryReader(blob,l.vocab,l.coordinates,digest,expected_owner_scope_sha256="c"*64).restore(0).sha256()==l.sha256()
    with pytest.raises(ValueError):WeightedTeacherHistoryReader(blob,l.vocab,l.coordinates,digest)
    with pytest.raises(ValueError):WeightedTeacherHistoryReader(blob,l.vocab,l.coordinates,digest,expected_owner_scope_sha256="d"*64)
