"""Training-only local STOP projector intervention, exact original rank-one writer.
Protect earlier actually observed ONSET margins from the current STOP update.
No external W fit, inference change, label-derived context or extra physical ticks.
"""
from __future__ import annotations
import hashlib,inspect,math
import numpy as np
import torch
from fresh_source_alias_capture import tensor

MODES=('stock','stop_guard','mass_sham')
CAP=12
RANK_RTOL=1e-8

def req(ok,msg):
    if not ok:raise RuntimeError(msg)

def sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def directions(x,bank,mode):
    req(mode in MODES and x.ndim==1 and x.dtype==torch.float32 and x.device.type=='cpu'and bool(torch.isfinite(x).all()),'invalid actual read')
    native=x.detach().double();norm=float(native.norm());req(norm>1e-8,'degenerate eventful read')
    if mode=='stock' or not bank:return x,dict(rank=0,native_norm=norm,requested_norm=norm,ratio=1.,max_projection_residual=None)
    a=torch.stack(bank).double();req(a.ndim==2 and a.shape[1]==x.numel()and len(a)<=CAP and bool(torch.isfinite(a).all()),'invalid actual prior ONSET bank')
    # Normalization changes no protected span. SVD detects numerical rank rather than forcing redundant columns.
    a=a/a.norm(dim=1,keepdim=True).clamp_min(1e-30);u,s,vh=torch.linalg.svd(a,full_matrices=False)
    rank=int((s>s[0]*RANK_RTOL).sum());Q=vh[:rank].T.contiguous()
    projected=native-Q@(Q.T@native);budget=float(projected.norm())
    if mode=='stop_guard':z=projected
    else:
        rng=np.random.default_rng(71037+4099*rank+11*x.numel());rand,_=np.linalg.qr(rng.normal(size=(x.numel(),rank)),mode='reduced');q=torch.from_numpy(rand)
        z=native-q@(q.T@native);zn=float(z.norm());req(zn>1e-12,'degenerate sham residual')
        z=z*(budget/zn)
    z=z.to(x);ratio=float(z.double().norm())/norm
    req(ratio<=1.+2e-6,'local update amplification')
    residual=float((a@z.double()).abs().max())
    if mode=='stop_guard':req(residual<2e-6*max(1.,norm),'represented orthogonal projection failed')
    return z,dict(rank=rank,native_norm=norm,requested_norm=float(z.double().norm()),ratio=ratio,max_projection_residual=residual,guard_budget=budget)

class Guard:
    def __init__(self,mode,emit):
        req(mode in MODES,'mode');self.mode=mode;self.emit=emit;self.bank={};self.scope=None;self.loop=None;self.original=None
    def attach(self,scope,loop,original):
        req(self.scope is None and self.loop is None,'nested projector guard');self.scope=scope;self.loop=loop;self.original=original
    def detach(self):self.scope=None;self.loop=None;self.original=None
    def __call__(self,weights,features,error,gain,**kw):
        c=self.scope.current if self.scope else None;loop=self.loop
        req(c is not None and weights is loop.w_projector and self.scope.active and kw.get('optimizer')=='sgd'and kw.get('weight_decay')==0.0,'unbound or non-SGD native projector')
        req(math.isfinite(gain) and gain>0 and features.ndim==1 and len(error)==weights.shape[1]and bool(torch.isfinite(error).all()),'native CE call')
        target=c['target'];col=loop.token_to_col[target];eos=loop.token_to_col[50256]
        req(float(error[col])>0 and int((error>0).sum())==1,'actual native teacher error')
        role=c['role'];req(role in ('ONSET','STOP'),'fixed one-token lesson position')
        bank=list(self.bank.items());prior=[v[0]for _,v in bank];targets=[loop.token_to_col[v[1]]for _,v in bank]
        if role=='STOP':z,mathrow=directions(features,prior,self.mode)
        else:z,mathrow=directions(features,[],'stock')
        def margins():
            if not prior:return torch.empty(0,dtype=torch.float64)
            X=torch.stack(prior).double();diff=(weights[:,targets].double()-weights[:,eos:eos+1].double()).T;return (X*diff).sum(dim=1)
        before=margins();out=self.original(weights,z,error,gain,**kw);after=margins();drift=after-before
        if role=='STOP'and self.mode=='stop_guard'and len(prior):
            req(float(drift.abs().max())<=3e-5*max(1.,float(before.abs().max())),'represented STOP protection failed')
        record=dict(stage='projector_guard',mode=self.mode,role=role,lesson_id=c['lesson_id'],target=target,ticks=list(c['ticks']),teacher_w_before=c['w_before'],feature=tensor(features),projected=tensor(z),native_error_sha=sha(error),gain=float(gain),native_error_norm=float(error.double().norm()),protected=[dict(source=k,feature_sha=sha(v[0]),target=v[1],error_target=float(error[loop.token_to_col[v[1]]]),error_eos=float(error[eos]))for k,v in bank],prior_margins=before.tolist(),after_margins=after.tolist(),margin_drift=drift.tolist(),native_update_norm=out[0],native_applied_norm=out[1],math=mathrow,execution_permitted=False)
        self.emit(record)
        if role=='ONSET':
            source=c['lesson_id'].split('-',2)[2];self.bank[source]=(features.detach().clone(),target)
            req(len(self.bank)<=CAP,'bounded causal ONSET bank')
        return out
