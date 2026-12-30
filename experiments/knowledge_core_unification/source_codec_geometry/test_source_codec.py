import torch,pytest
from dataclasses import replace
from torch.nn import functional as F
from source_codec import *
def make():
    q=F.normalize(torch.linspace(-1,1,64),dim=0);u=unit(q);t=torch.zeros(64,dtype=torch.float64);t[3]=1;t=F.normalize(t-(t@u)*u,dim=0);y=(math.cos(.35)*u+math.sin(.35)*t).float();prompt='color tan';w=witness('s',prompt,[123,456],sha(prompt.encode()),dict(ids=[456],literal='tan',role=ROLE,sites=[1],span=[6,9],template=0));return q,y,w

def test_exact_native_matched_same_norm_and_angle():
    q,y,w=make();a,sa=counterfactual(q,y,w,'s',.35);b,sb=counterfactual(q,y,w,'s',.35,True);assert sa=='OBSERVED_SOURCE_TANGENT'and sb=='MATCHED_SHAM';assert abs(angle(q,a)-.35)<2e-6 and abs(angle(q,b)-.35)<2e-6;assert abs(float(a.norm()-b.norm()))<1e-6;u,t=observed_tangent(q,a);_,z=observed_tangent(q,b);assert abs(float(t@z))<2e-6;assert not compare(a,b)['token_equal']

def test_unknown_or_foreign_exact_original_no_direction():
    q,y,w=make()
    for z in (None,replace(w,role='unknown'),replace(w,key='foreign')):
        out,status=counterfactual(q,y,z,'s',.35);assert out is q and status=='EXACT_UNKNOWN_OR_FOREIGN_FALLBACK';assert compare(q,out)['raster_equal']and compare(q,out)['token_equal']

def test_source_span_and_bpe_tamper_refuse():
    prompt='color tan';kw=dict(ids=[456],literal='tan',role=ROLE,sites=[1],span=[6,9],template=0)
    for bad in (dict(kw,literal='red'),dict(kw,sites=[0])):
        with pytest.raises(ValueError):witness('s',prompt,[123,456],sha(prompt.encode()),bad)

def test_degenerate_sham_refuse_without_replacement():
    u=torch.ones(64,dtype=torch.float64);u=u/u.norm();t=torch.tensor([1.,-1.]*32,dtype=torch.float64);t=t/t.norm()
    with pytest.raises(ValueError,match='degeneracy'):matched_sham(u,t)

def test_raw_bytes_tamper_and_invalid_angle():
    q,y,w=make();b=raw(q);p=dict(shape=[64],dtype='float32',sha256='0'*64,b64=base64.b64encode(b).decode())
    with pytest.raises(ValueError,match='SHA'):source_packet(p)
    with pytest.raises(ValueError,match='preregistered'):counterfactual(q,y,w,'s',.23)
