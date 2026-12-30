"""Experimental native wave8 two observed feature witnesses per source."""
import math
import numpy as np
import torch
import margin_guard as mg
from stop_guard import Guard as StopGuard
from read_guard import full_scores,sh,req
from projector_guard import sha
from fresh_source_alias_capture import tensor
from slab import intervals,project,margins
from trust import acquire
from align import choose as align_choose
from joint_relaxed import choose as joint_choose
from probe_authority import ProbeAuthorityBank

class DualGuard(StopGuard):
    def __init__(self,emit,writer,prior,current,phase=3):
        req(phase==3 and set(prior)==set(current)and len(prior)==36,"exact same dual source witness inventory")
        for k in prior:
            req(all(prior[k][v]==current[k][v]for v in ("target","row"))and prior[k]["kind"]==current[k]["kind"]=="actual_current_training_probe","genuinely observed same source anchors")
        super().__init__("joint_stop",emit,writer,current,phase)
        self.old=ProbeAuthorityBank(writer,prior)
    def detach(self):
        try:super().detach()
        finally:self.old.close()
    def _both(self,sid,pt):
        current=self.prior.check(sid,pt);prior=self.old.check(sid,pt)
        req(len(current)==len(prior)==36,"both actual source fact witness banks")
        for a,b in zip(prior,current):
            req(all(a[k]==b[k]for k in ("source","row","fact_digest","fact_epoch","fact_source_epoch","query_source_epoch","kind")),"one exact source fact across observed anchors")
        return prior,current
    def _rows(self,sid,stop):
        keys=sorted(self.probes)if stop else sorted(set(self.probes)-{sid})
        return [(a,k,bank[k])for a,bank in (("prior",self.old.probes),("current",self.probes))for k in keys]
    def __call__(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope else None;loop=self.loop
        req(c is not None and self.scope.active and W is loop.w_projector and kw.get("optimizer")=="sgd"and kw.get("weight_decay")==0.,"actual local native SGD")
        role=c["role"];target=c["target"];sid=c["lesson_id"].split("-",2)[2];stop=role=="STOP"
        req(role in ("ONSET","STOP")and stop==(target==50256)and sid in self.probes and math.isfinite(gain)and gain>0 and x.dtype==torch.float32 and x.shape==(516,)and bool(torch.isfinite(x).all())and float(x.norm())>1e-8 and bool(torch.isfinite(e).all())and float(e[loop.token_to_col[target]])>0 and int((e>0).sum())==1,"actual scored native role and CE")
        pt=self.probes[sid]["target"];req(stop or target==pt,"actual native acquired ONSET target")
        auth=self._both(sid,pt)
        rows=self._rows(sid,stop);X=np.stack([r["x"]for _,_,r in rows]);y=np.array([loop.token_to_col[r["target"]]for _,_,r in rows],np.int64)
        ed=e.detach().double().numpy();xd=x.detach().double().numpy();before=full_scores(W,X);m=margins(before,y);floor_value=.01 if stop else .05
        f=np.clip(m,0.,floor_value);strict=np.clip(m,0.,.05);positive=m>0
        old_records=[];prev=list(self.bank.items());eos=loop.token_to_col[50256]
        if not stop:
            lo,hi,_,_=intervals(before,y,ed,gain);_,_,meta=project(xd,X,lo,hi);_,tm=acquire(xd,X,lo,hi)
            chosen,_,am=align_choose(xd,self.probes[sid]["x"],X,lo,hi);orig=x
        else:
            if prev:
                oldX=torch.stack([r[0]for k,r in prev]).double();cols=[loop.token_to_col[r[1]]for k,r in prev]
                def old_margin():return (oldX*(W[:,cols].double()-W[:,eos:eos+1].double()).T).sum(1)
                old=old_margin();oldf=old.clamp(min=0.,max=mg.FLOOR);eligible=old>0.
                A=gain*(e[cols].double()-e[eos].double())[:,None]*oldX
                orig,original_math=mg.project(x,A[eligible],(oldf-old)[eligible])
                mat=A[eligible].numpy();rhs=(oldf-old)[eligible].numpy()
            else:
                orig=x;original_math=dict(active=0,sweeps=0,fallback=False,ratio=1.)
                mat=np.empty((0,516),np.float64);rhs=np.empty(0,np.float64)
            chosen,_,meta=joint_choose(xd,orig.detach().double().numpy(),X,before,y,ed,gain,mat,rhs,.01)
        q=torch.from_numpy(chosen.astype(np.float32));native=margins(before+gain*np.outer(X@orig.double().numpy(),ed),y);pred=margins(before+gain*np.outer(X@q.double().numpy(),ed),y)
        wp=sha(W);again=self._both(sid,pt);req(auth==again,"dual source banks before actual native write")
        out=self.original(W,q,e,gain,**kw)
        after_auth=self._both(sid,pt);req(auth==after_auth,"dual source banks after actual native write")
        ar=dict(stage="probe_authority_stop"if stop else "probe_authority",lesson_id=c["lesson_id"],source=sid,checks=3,records=after_auth[1],prior_records=after_auth[0],execution_permitted=False)
        if stop:ar["acquired_target"]=pt
        self.emit(ar)
        after=full_scores(W,X);a=margins(after,y);delta=float(np.max(np.abs(a-pred)))
        losses=int(np.sum(positive&(a<f-3e-5)));cross=int(np.sum(positive&(a<=0)));strict_losses=int(np.sum(positive&(a<strict-3e-5)))
        req(delta<3e-5*max(1.,float(np.max(np.abs(a))))and losses==0 and cross==0 and float(q.double().norm())<=float(orig.double().norm())+2e-6,"represented dual actual source survival")
        rr=[dict(anchor=anchor,source=k,target=r["target"],row=r["row"],feature_sha=r["feature_sha"],before=float(m[i]),floor=float(f[i]),predicted=float(pred[i]),after=float(a[i]),eligible=bool(positive[i]))for i,(anchor,k,r)in enumerate(rows)]
        common=dict(lesson_id=c["lesson_id"],source=sid,records=rr,weight_before=wp,weight_after=sha(W),score_before_sha=sh(before),score_after_sha=sh(after),active_floor_losses=losses,positive_margin_crossings=cross,rounding_delta=delta,execution_permitted=False)
        if stop:
            if prev:
                oa=old_margin();op=old+A@q.double();on=old+A@x.double()
                req(float((oa-op).abs().max())<3e-5 and (not bool(eligible.any())or float((oldf[eligible]-oa[eligible]).max())<=3e-5),"original native teacher target-vs-EOS floor retained")
                old_records=[dict(source=k,target=r[1],feature_sha=sha(r[0]),eligible=bool(eligible[i]),before=float(old[i]),floor=float(oldf[i]),native=float(on[i]),predicted=float(op[i]),after=float(oa[i]))for i,(k,r)in enumerate(prev)]
            for i,r in enumerate(rr):r.update(strict_floor=float(strict[i]),original=float(native[i]))
            self.emit(dict(stage="all_rival_stop_guard",original_direction=tensor(orig),original_math=original_math,math=meta,strict_floor_losses=strict_losses,**common))
            mm=dict(active=original_math["active"],sweeps=original_math["sweeps"],fallback=original_math["fallback"],ratio=float(q.double().norm()/x.double().norm()))
        else:
            for i,r in enumerate(rr):r.update(stock=float(native[i]),lower=float(lo[i])if np.isfinite(lo[i])else None,upper=float(hi[i])if np.isfinite(hi[i])else None)
            self.emit(dict(stage="all_rival_guard",phase=self.phase,policy="read_aligned",math=meta,trust_math=tm,alignment_math=am,current_source_read_kind=self.probes[sid]["kind"],current_source_read_sha=self.probes[sid]["feature_sha"],actual_current_dot=float(xd@q.double().numpy()),actual_read_dot=float(self.probes[sid]["x"]@q.double().numpy()),full_vocabulary=W.shape[1],**common))
            mm=dict(active=meta["active"],sweeps=meta["sweeps"],fallback=meta["fallback"],ratio=float(q.double().norm()/x.double().norm()))
        self.emit(dict(stage="margin_guard",mode="protect",role=role,lesson_id=c["lesson_id"],target=target,ticks=list(c["ticks"]),teacher_w_before=c["w_before"],feature=tensor(x),projected=tensor(q),native_error_sha=sha(e),gain=float(gain),records=old_records,math=mm,native_update_norm=out[0],native_applied_norm=out[1],execution_permitted=False))
        if stop:self.emit(dict(stage="projector_chain",lesson_id=c["lesson_id"],role="STOP",before=wp,after=sha(W),execution_permitted=False))
        else:
            self.bank[sid]=(x.detach().clone(),target);req(len(self.bank)<=mg.CAP,"bounded original STOP guard")
        return out
