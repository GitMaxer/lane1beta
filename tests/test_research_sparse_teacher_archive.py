import torch,hashlib,pytest
from ziwago.research.native_continual import TrainingCapture
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.sparse_teacher_archive import pack,restore

def test_sparse_and_dense_exact_bitpatterns_and_future_revision():
    l=WeightedTeacherLedger((0,1,2),"a"*64,32)
    def c(key,x):
        a=TrainingCapture(key,key,"old_train",hashlib.sha256(key.encode()).hexdigest(),l.vocab,l.coordinates,x,torch.tensor([1]),1,1,0);w=torch.ones(1,dtype=torch.float64);return a,w,receipt(a,w)
    x=torch.zeros(1,32);x[0,2]=.75;x[0,5]=-0.;a=c("a",x);b=c("b",torch.ones(1,32))
    l.revise(add=(a,b),expected_sha256=l.sha256());blob=pack(l);sha=hashlib.sha256(blob).hexdigest();r=restore(blob,l.vocab,l.coordinates,sha)
    assert r.sha256()==l.sha256() and torch.equal(r.active["a"][1].view(torch.int32),x.view(torch.int32))
    with pytest.raises(ValueError):restore(blob,l.vocab,l.coordinates,sha,max_decoded_bytes=1)
    with pytest.raises(ValueError):restore(blob+b"x",l.vocab,l.coordinates,sha)
    c1=c("c",torch.arange(32,dtype=torch.float32)[None]);f=l.revise(add=(c1,),retract=(("a",a[2]),),expected_sha256=l.sha256());g=r.revise(add=(c1,),retract=(("a",a[2]),),expected_sha256=r.sha256())
    assert torch.equal(f.materialize(),g.materialize()) and l.sha256()==r.sha256()
