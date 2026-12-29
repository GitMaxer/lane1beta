"""Pure protected rank-one feature candidate; no default hooks, no owner mutation."""
import hashlib,inspect,math
from pathlib import Path
import torch
from ziwago.cortex.spiking_language import _update_projector as native_update
from ziwago.organism.trainer_handoff import runtime_source_sha256
RUNTIME='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
PIN='c808faff504e2fde6a7dbb30c2d0214d456245e8c389410fd3c94b8822745a1f'
def req(v,m):
 if not v:raise ValueError(m)
def sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def candidate(x,Q,mode):
 req(mode in ('stock','protected','norm_sham')and x.dtype==torch.float32 and x.device.type=='cpu'and x.ndim==1 and Q.dtype==torch.float64 and Q.device.type=='cpu'and Q.ndim==2 and Q.size(0)==x.numel(),'exact writer candidate shapes')
 req(bool(torch.isfinite(x).all())and bool(torch.isfinite(Q).all())and float(x.norm())>0,'finite eventful input')
 req(torch.allclose(Q.T@Q,torch.eye(Q.size(1),dtype=Q.dtype),rtol=0,atol=1e-8),'orthonormal old observed span')
 xd=x.double();r=(xd-Q@(Q.T@xd)).float();ratio=float(r.double().norm()/xd.norm())
 req(ratio<=1.+1e-6,'candidate must not amplify credit')
 if mode=='stock':y=x
 elif mode=='protected':y=r
 else:y=x*ratio
 return y,dict(ratio=ratio,read_norm=float(x.double().norm()),update_read_norm=float(y.double().norm()),protected_component_norm=float((Q.T@y.double()).norm()),actual_input_sha=sha(x),candidate_sha=sha(y))
def writer(W,x,e,gain,Q,mode,optimizer='sgd',weight_decay=0.):
 # Deliberately narrow contract: decays/optimizer state require different law.
 req(runtime_source_sha256()==RUNTIME and hashlib.sha256(inspect.getsource(native_update).encode()).hexdigest()==PIN,'exact native rank-one writer')
 req(optimizer=='sgd' and weight_decay==0. and type(gain)in (float,int)and math.isfinite(gain)and 0<gain<=.05,'unsupported optimizer or dose')
 req(W.dtype==torch.float32 and W.device.type=='cpu'and W.ndim==2 and W.shape==(x.numel(),e.numel()) and e.ndim==1 and e.dtype==torch.float32 and e.device.type=='cpu'and bool(torch.isfinite(W).all())and bool(torch.isfinite(e).all()),'actual native writer input')
 y,rec=candidate(x,Q,mode)
 norm,applied=native_update(W,y,e,gain,optimizer='sgd',weight_decay=0.)
 return dict(rec,requested_native_norm=norm,applied_native_norm=applied)
