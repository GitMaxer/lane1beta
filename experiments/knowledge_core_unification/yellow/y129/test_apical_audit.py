import base64,hashlib
import torch
import pytest
from audit_apical import audit_step

def ten(t):
 a=t.detach().contiguous().numpy();b=a.tobytes();return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(b).hexdigest(),b64=base64.b64encode(b).decode())
def fixture():
 rows=torch.tensor([1,4,8]);x=torch.tensor([.2,.3,.1]);w=torch.arange(12,dtype=torch.float32).reshape(3,4)*.001;slow=torch.tensor([.1,.2,.3]);gain=12.;target=10;col=1;cb=dict(source="train-0",row=3,tick=1300,trace_payload=[10,50256],actual_error=.4)
 e=-torch.softmax((x@w)*gain,dim=0);e[col]+=1.
 base=.85*max(.1,min(2.2,.5+abs(cb["actual_error"])));bound=gain*base*float(x.square().sum())*float(e.abs().max());scale=base*min(1.,.5/bound)
 d=(torch.outer(x,e)*scale)*(1./(1.+18.*slow)).unsqueeze(1);after=w+d;sa=(slow*(1.-.002)+.85*(d.abs().sum(1)/4)).clamp(0.,4.)
 r=dict(source=cb["source"],row=3,tick=1300,position=0,target=target,target_col=col,active_tokens=[9,10,11,50256],rows=ten(rows),drives=ten(x),error=ten(e),replay_gain=gain,scale=scale,kappa=18.,lambda_cons=.85,decay=.002,trace_cap=4.,slow_before=ten(slow),slow_after=ten(sa),weights_before=[ten(v)for v in w],weights_after=[ten(v)for v in after],outside_unchanged=True,inactive_unchanged=True,max_logit_step=bound*scale/base,w_before="a",w_after="b")
 return r,cb
def test_exact_sparse_native_algebra():
 r,c=fixture();d=audit_step(r,c);assert d["rows"]==3 and d["actual_delta_norm"]>0
def test_source_and_original_weight_receipt_refusal():
 r,c=fixture();r["target"]=11
 with pytest.raises(ValueError):audit_step(r,c)
 r,c=fixture();r["weights_after"][0]=r["weights_before"][0]
 with pytest.raises(ValueError):audit_step(r,c)
