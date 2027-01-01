"""Experimental native ONSET all-rival guard, no inference hook."""
import hashlib,math
import numpy as np
import torch
import margin_guard as mg
from projector_guard import sha
from fresh_source_alias_capture import tensor
from slab import intervals,project,margins
from trust import acquire
from align import choose as align_choose
from tradeoff import choose as relaxed_choose
from probe_authority import ProbeAuthorityBank
def req(v,m):
    if not v:raise RuntimeError(m)
def full_scores(W,X):
    S=np.empty((len(X),W.shape[1]),np.float64)
    for lo in range(0,W.shape[1],4096):
        S[:,lo:lo+4096]=X@W[:,lo:lo+4096].detach().double().numpy()
    return S
def sh(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
class Guard(mg.Guard):
    def __init__(self,mode,emit,writer,probes,phase):
        super().__init__("protect",emit);req(mode in ("relaxed",),"fixed arm");self.policy=mode;self.writer=writer;self.prior=ProbeAuthorityBank(writer,probes);self.probes=self.prior.probes;self.phase=phase
    def detach(self):
        super().detach();self.prior.close()
    def __call__(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope else None;loop=self.loop
        req(c is not None and self.scope.active and W is loop.w_projector and kw.get("optimizer")=="sgd" and kw.get("weight_decay")==0.,"actual native local SGD")
        role=c["role"];target=c["target"];source=c["lesson_id"].split("-",2)[2]
        req(role in ("ONSET","STOP") and (role=="STOP")== (target==50256) and math.isfinite(gain) and gain>0 and x.dtype==torch.float32 and x.shape==(516,) and bool(torch.isfinite(x).all()) and float(x.norm())>1e-8 and bool(torch.isfinite(e).all()),"actual scored position")
        req(float(e[loop.token_to_col[target]])>0 and int((e>0).sum())==1,"actual original CE")
        if not self.probes or role=="STOP":
            before=sha(W) if self.phase>1 else None
            out=super().__call__(W,x,e,gain,**kw)
            if self.phase>1:self.emit(dict(stage="projector_chain",lesson_id=c["lesson_id"],role=role,before=before,after=sha(W),execution_permitted=False))
            return out
        pre_authority=self.prior.check(source,target)
        req(source in self.probes,"actual acquired rehearsal source in current probe inventory");keys=sorted(set(self.probes)-{source});X=np.stack([self.probes[s]["x"]for s in keys]);y=np.array([loop.token_to_col[self.probes[s]["target"]]for s in keys],np.int64)
        ed=e.detach().double().numpy();xd=x.detach().double().numpy();before=full_scores(W,X);l,h,m,f=intervals(before,y,ed,gain)
        z,ray,meta=project(xd,X,l,h);trust,tm=acquire(xd,X,l,h)
        original_floor=f.copy();floor_value=.01
        qsrc=self.probes[source];read=qsrc["x"]
        if qsrc["kind"]=="actual_current_training_probe":
            aligned,strict,am=relaxed_choose(xd,read,X,before,y,ed,gain,floor_value)
            l,h,m,f=intervals(before,y,ed,gain,floor_value)
            am["fallback"]=None
        else:
            aligned=trust;floor_value=.05;am=dict(fallback="actual_current_probe_unavailable",strict_teacher_dot=float(xd@trust),chosen_teacher_dot=float(xd@trust),strict_read_dot=float(read@trust),chosen_read_dot=float(read@trust),execution_permitted=False)
        chosen=aligned
        q=torch.from_numpy(chosen.astype(np.float32));native=margins(before+gain*np.outer(X@xd,ed),y);pred=margins(before+gain*np.outer(X@q.double().numpy(),ed),y);wp=sha(W)
        before_write=self.prior.check(source,target);req(pre_authority==before_write,"source bank changed during candidate direction")
        out=self.original(W,q,e,gain,**kw);post_authority=self.prior.check(source,target);req(before_write==post_authority,"source bank changed during actual local update")
        self.emit(dict(stage="probe_authority",lesson_id=c["lesson_id"],source=source,checks=3,records=post_authority,execution_permitted=False))
        after=full_scores(W,X);a=margins(after,y);delta=float(np.max(np.abs(a-pred)))
        req(delta<3e-5*max(1.,float(np.max(np.abs(a)))),"actual rounded rank-one margin arithmetic")
        protected=m>0;loss=int(np.sum((a<f-3e-5)&protected));cross=int(np.sum((a<=0)&protected))
        req(loss==0 and cross==0,"actual rounded current survival floor violation")
        original_loss=int(np.sum((a<original_floor-3e-5)&protected))
        req(float(xd@q.double().numpy())>=am["strict_teacher_dot"]-2e-5 and float(read@q.double().numpy())>=am["strict_read_dot"]-2e-5,"actual represented strict baseline progress")
        records=[dict(source=s,target=self.probes[s]["target"],feature_sha=self.probes[s]["feature_sha"],row=self.probes[s]["row"],before=float(m[i]),floor=float(f[i]),original_floor=float(original_floor[i]),stock=float(native[i]),predicted=float(pred[i]),after=float(a[i]),eligible=bool(protected[i]),lower=float(l[i]) if np.isfinite(l[i]) else None,upper=float(h[i]) if np.isfinite(h[i]) else None)for i,s in enumerate(keys)]
        self.emit(dict(stage="all_rival_guard",phase=self.phase,policy=self.policy,source=source,lesson_id=c["lesson_id"],records=records,math=meta,trust_math=tm,alignment_math=am,floor_value=floor_value,original_floor_losses=original_loss,current_source_read_kind=qsrc["kind"],current_source_read_sha=qsrc["feature_sha"],actual_current_dot=float(xd@q.double().numpy()),actual_read_dot=float(read@q.double().numpy()),weight_before=wp,weight_after=sha(W),score_before_sha=sh(before),score_after_sha=sh(after),full_vocabulary=W.shape[1],active_floor_losses=loss,positive_margin_crossings=cross,rounding_delta=delta,execution_permitted=False))
        self.emit(dict(stage="margin_guard",mode="protect",role=role,lesson_id=c["lesson_id"],target=target,ticks=list(c["ticks"]),teacher_w_before=c["w_before"],feature=tensor(x),projected=tensor(q),native_error_sha=sha(e),gain=float(gain),records=[],math=dict(active=meta["active"],sweeps=meta["sweeps"],fallback=meta["fallback"],ratio=float(q.double().norm()/x.double().norm())),native_update_norm=out[0],native_applied_norm=out[1],execution_permitted=False))
        self.bank[source]=(x.detach().clone(),target);req(len(self.bank)<=mg.CAP,"bounded original STOP guard")
        return out
