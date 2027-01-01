"""Experimental native STOP protection; strict read-aligned ONSET unchanged."""
import math
import numpy as np
import torch
import margin_guard as mg
from read_guard import Guard as ReadGuard,full_scores,sh,req
from projector_guard import sha
from fresh_source_alias_capture import tensor
from slab import margins
from joint_relaxed import choose
class Guard(ReadGuard):
    def __init__(self,mode,emit,writer,probes,phase):
        req(mode=="joint_stop","fixed Y107 arm")
        super().__init__("read_aligned",emit,writer,probes,phase)
    def __call__(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope else None;loop=self.loop
        req(c is not None and self.scope.active and W is loop.w_projector and kw.get("optimizer")=="sgd"and kw.get("weight_decay")==0.,"actual local native SGD")
        if c["role"]!="STOP":return super().__call__(W,x,e,gain,**kw)
        req(c["target"]==50256 and math.isfinite(gain)and gain>0 and x.dtype==torch.float32 and x.shape==(516,)and bool(torch.isfinite(x).all())and float(x.norm())>1e-8 and bool(torch.isfinite(e).all())and float(e[loop.token_to_col[50256]])>0 and int((e>0).sum())==1,"actual original STOP CE")
        sid=c["lesson_id"].split("-",2)[2];req(sid in self.probes,"actual acquired source")
        pt=self.probes[sid]["target"];authority=self.prior.check(sid,pt)
        keys=sorted(self.probes);Q=np.stack([self.probes[k]["x"]for k in keys]);y=np.array([loop.token_to_col[self.probes[k]["target"]]for k in keys],np.int64)
        ed=e.detach().double().numpy();xd=x.detach().double().numpy();before=full_scores(W,Q);m=margins(before,y);f=np.clip(m,0.,.01);fstrict=np.clip(m,0.,.05);positive=m>0
        prev=list(self.bank.items());eos=loop.token_to_col[50256]
        if prev:
            X=torch.stack([r[0]for k,r in prev]).double();cols=[loop.token_to_col[r[1]]for k,r in prev]
            def old_margin():return (X*(W[:,cols].double()-W[:,eos:eos+1].double()).T).sum(1)
            old=old_margin();floor=old.clamp(min=0.,max=mg.FLOOR);eligible=old>0.
            coeff=gain*(e[cols].double()-e[eos].double());A=coeff[:,None]*X
            original,original_math=mg.project(x,A[eligible],(floor-old)[eligible])
            mat=A[eligible].numpy();rhs=(floor-old)[eligible].numpy()
        else:
            original=x;original_math=dict(active=0,sweeps=0,fallback=False,ratio=1.)
            mat=np.empty((0,516),np.float64);rhs=np.empty(0,np.float64)
        v,_,meta=choose(xd,original.detach().double().numpy(),Q,before,y,ed,gain,mat,rhs,.01)
        q=torch.from_numpy(v.astype(np.float32));native=margins(before+gain*np.outer(Q@original.double().numpy(),ed),y);pred=margins(before+gain*np.outer(Q@q.double().numpy(),ed),y)
        wp=sha(W);again=self.prior.check(sid,pt);req(authority==again,"source bank before STOP unchanged")
        out=self.original(W,q,e,gain,**kw);post=self.prior.check(sid,pt);req(again==post,"source bank after STOP unchanged")
        self.emit(dict(stage="probe_authority_stop",lesson_id=c["lesson_id"],source=sid,acquired_target=pt,checks=3,records=post,execution_permitted=False))
        after=full_scores(W,Q);a=margins(after,y);delta=float(np.max(np.abs(a-pred)))
        losses=int(np.sum(positive&(a<f-3e-5)));cross=int(np.sum(positive&(a<=0)));strict=int(np.sum(positive&(a<fstrict-3e-5)))
        req(delta<3e-5 and losses==0 and cross==0 and float(q.double().norm())<=float(original.double().norm())+2e-6,"represented source survival STOP")
        old_records=[]
        if prev:
            oa=old_margin();op=old+A@q.double();on=old+A@x.double()
            req(float((oa-op).abs().max())<3e-5 and (not bool(eligible.any())or float((floor[eligible]-oa[eligible]).max())<=3e-5),"original teacher target-vs-EOS floor preserved")
            old_records=[dict(source=k,target=r[1],feature_sha=sha(r[0]),eligible=bool(eligible[i]),before=float(old[i]),floor=float(floor[i]),native=float(on[i]),predicted=float(op[i]),after=float(oa[i]))for i,(k,r)in enumerate(prev)]
        rows=[dict(source=k,target=self.probes[k]["target"],row=self.probes[k]["row"],feature_sha=self.probes[k]["feature_sha"],before=float(m[i]),floor=float(f[i]),strict_floor=float(fstrict[i]),original=float(native[i]),predicted=float(pred[i]),after=float(a[i]),eligible=bool(positive[i]))for i,k in enumerate(keys)]
        self.emit(dict(stage="all_rival_stop_guard",lesson_id=c["lesson_id"],source=sid,original_direction=tensor(original),original_math=original_math,math=meta,records=rows,weight_before=wp,weight_after=sha(W),score_before_sha=sh(before),score_after_sha=sh(after),active_floor_losses=losses,positive_margin_crossings=cross,strict_floor_losses=strict,rounding_delta=delta,execution_permitted=False))
        self.emit(dict(stage="margin_guard",mode="protect",role="STOP",lesson_id=c["lesson_id"],target=50256,ticks=list(c["ticks"]),teacher_w_before=c["w_before"],feature=tensor(x),projected=tensor(q),native_error_sha=sha(e),gain=float(gain),records=old_records,math=dict(active=original_math["active"],sweeps=original_math["sweeps"],fallback=original_math["fallback"],ratio=float(q.double().norm()/x.double().norm())),native_update_norm=out[0],native_applied_norm=out[1],execution_permitted=False))
        self.emit(dict(stage="projector_chain",lesson_id=c["lesson_id"],role="STOP",before=wp,after=sha(W),execution_permitted=False))
        return out
