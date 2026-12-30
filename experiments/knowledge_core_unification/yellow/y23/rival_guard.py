"""Experimental Q4 training-only frozen-source rival-margin guard.

All geometry, native source/row writes and decoder inference remain Y22.
Only the represented feature of an original SGD rank-one credit can change.
"""
import math
import numpy as np
import torch
import margin_guard as mg
from fresh_source_alias_capture import tensor
from projector_guard import sha

ARMS=("base","rival","dose","sham")
SEEDS=(3233,3277,3299)
FLOOR=.05
def req(v,m):
    if not v:raise RuntimeError(m)

def compress(features,coefs,bounds,eligible):
    """Exact real-arithmetic dominance: at most two scalar bounds per feature.

    For c * <p,z> >= b, c>0 gives a lower bound, c<0 gives an
    upper bound. Only the strongest of each sign is necessary. A zero
    coefficient with b<=0 is redundant. Inputs are explicit FP64 rows.
    """
    p=np.asarray(features,dtype=np.float64);c=np.asarray(coefs,dtype=np.float64);b=np.asarray(bounds,dtype=np.float64);mask=np.asarray(eligible,dtype=bool)
    req(p.ndim==2 and c.shape==b.shape==mask.shape and c.shape[0]==len(p) and c.shape[1]<=4 and len(p)<=20 and np.all(np.isfinite(p))and np.all(np.isfinite(c))and np.all(np.isfinite(b))and np.all(b[mask]<=0),"bounded finite old-source constraints")
    rows=[];rhs=[];indices=[]
    for i in range(len(p)):
        for sign in (1,-1):
            js=np.flatnonzero(mask[i]&(sign*c[i]>0))
            if not len(js):continue
            # Normalize coeff by magnitude, then choose most restrictive bound.
            v=b[i,js]/np.abs(c[i,js])
            j=int(js[int(np.argmax(v))])
            rows.append(sign*p[i]);rhs.append(float(b[i,j]/abs(c[i,j])));indices.append([i,j])
    return np.asarray(rows,dtype=np.float64).reshape(-1,p.shape[1]),np.asarray(rhs,dtype=np.float64),indices

def bounded_project(u,A,b):
    """Bounded dual-coordinate projection, origin always feasible.

    Exact local halfspace solution if converged; otherwise use a certified
    feasible, norm-bounded iterate or conservative radial fallback.
    """
    x=u.detach().numpy().astype(np.float64);A=np.asarray(A,dtype=np.float64).reshape(-1,len(x));b=np.asarray(b,dtype=np.float64)
    req(len(A)<=64 and b.shape==(len(A),) and np.isfinite(A).all() and np.isfinite(b).all() and np.all(b<=0),"bounded joint projection")
    n=np.linalg.norm(A,axis=1);keep=n>1e-14;A=A[keep]/n[keep,None];b=b[keep]/n[keep]
    xi=float(np.linalg.norm(x));dot=A@x
    if not len(A)or np.all(dot>=b):return u,dict(active=0,sweeps=0,converged=True,fallback=False,ratio=1.,max_violation=0.)
    z=x.copy();dual=np.zeros(len(A));conv=False
    for epoch in range(128):
        prior=z.copy()
        for i,row in enumerate(A):
            d=max(0.,dual[i]+b[i]-float(row@z))-dual[i];dual[i]+=d;z+=d*row
        if np.linalg.norm(z-prior)<1e-10 and np.max(np.maximum(b-A@z,0))<1e-10:conv=True;break
    fallback=False
    if np.linalg.norm(z)>xi+1e-8 or np.max(b-A@z)>1e-8:
        viol=dot<b;ratio=min(1.,float(np.min(b[viol]/dot[viol])))if np.any(viol)else 1.
        z=x*max(0.,ratio);fallback=True
    norm=float(np.linalg.norm(z))
    if norm>xi:z*=xi/norm
    result=torch.from_numpy(z.astype(np.float32));rr=result.numpy().astype(np.float64)
    violation=float(np.max(np.maximum(b-A@rr,0)))
    req(np.linalg.norm(rr)<=xi+1e-6 and violation<=2e-6,"represented joint certificate")
    return result,dict(active=int(np.count_nonzero(dot<b)),sweeps=epoch+1,converged=conv,fallback=fallback,ratio=float(np.linalg.norm(rr)/xi),max_violation=violation)

class FrozenBank:
    """Only captured actual A scored ONSET features, current source + row proof."""
    def __init__(self,writer,bank):
        req(0<len(bank)<=20,"bounded actual prior A features")
        self.writer=writer; self.entries={sid:(p.detach().clone(),int(t))for sid,(p,t)in bank.items()}
        self.targets=sorted({t for _,t in self.entries.values()});req(len(self.targets)==5,"exact five actually observed A content targets")
        self.seals={}
        for sid,(p,t) in self.entries.items():
            req(sid.startswith(("train-0-","train-1-")) and p.shape==(516,) and p.dtype==torch.float32 and bool(torch.isfinite(p).all()) and float(p.norm())>1e-8,"actual source feature")
            rr=writer.qualified_rows(sid);req(rr is not None and len(rr)==1,"one current acquired A row")
            row=rr[0];req(writer.row_current(row) and writer.ro.episode_trace_status(row)=="unique","actual current A native trace")
            self.seals[sid]=(row,writer.leaves[sid][0],writer.leaves[sid][1],writer.rows[row].receipt,sha(p))
        self.epochs=(writer.registry.epoch,writer.leaf_registry.epoch,writer.fact_registry.epoch,writer.fact_registry.sources.epoch)
        self.check(full=True)
    def check(self,full=False):
        w=self.writer
        req(self.epochs==(w.registry.epoch,w.leaf_registry.epoch,w.fact_registry.epoch,w.fact_registry.sources.epoch),"unchanged current A source epochs")
        for sid,(row,a,b,receipt,digest) in self.seals.items():
            p,t=self.entries[sid]
            req(w.leaf_current(sid) and w.leaves[sid][0]is a and w.leaves[sid][1]is b and w.rows[row].receipt is receipt and w.row_current(row) and sha(p)==digest,"current immutable A source/row/feature")
            if full:
                status,permit=w.qualify_fact(sid)
                req(status=="QUALIFIED" and permit is not None and w.current_fact(sid,permit),"independent current A fact support")
                w.fact_registry.release(permit)
                req(w.ro.episode_trace_status(row)=="unique","current native unique A trace")
    def declaration(self):
        return [dict(source=sid,target=t,feature=tensor(p),row=self.seals[sid][0],leaf_receipts=[r.occurrence_id for r in self.seals[sid][1:3]],first_source=self.seals[sid][3].source_id)for sid,(p,t)in self.entries.items()]

class RivalGuard(mg.Guard):
    def __init__(self,arm,emit,bank):
        super().__init__("protect",emit);req(arm in ARMS,"fixed credit arm");self.arm=arm;self.old=bank
        self.emit(dict(stage="frozen_A",credit_arm=arm,source_epochs=list(bank.epochs),entries=bank.declaration(),actual_targets=bank.targets,execution_permitted=False))
    def attach(self,scope,loop,original):
        self.old.check(full=True);super().attach(scope,loop,original)
    def __call__(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope else None;loop=self.loop
        req(c is not None and self.scope.active and W is loop.w_projector and kw.get('optimizer')=='sgd' and kw.get('weight_decay')==0.,"actual stock SGD only")
        req(math.isfinite(gain) and gain>0 and x.shape==(516,) and x.dtype==torch.float32 and bool(torch.isfinite(x).all()) and float(x.norm())>1e-8 and bool(torch.isfinite(e).all()),"actual scored finite rank-one")
        role=c["role"];target=c["target"];req(role in ("ONSET","STOP") and (role=="STOP")== (target==50256),"native position")
        col=loop.token_to_col[target];eos=loop.token_to_col[50256];req(float(e[col])>0 and int((e>0).sum())==1,"actual sparse CE teacher")
        source=c["lesson_id"].split("-",2)[2];req(source.startswith(("train-2-","train-3-")),"B-only actual source")
        self.old.check();prev=list(self.bank.items());records=[];mathrow=dict(active=0,sweeps=0,fallback=False,ratio=1.);u=x
        L=np.empty((0,x.numel()),dtype=np.float64);lb=np.empty(0,np.float64)
        if role=="STOP" and prev:
            X=torch.stack([r[0]for k,r in prev]).double();cols=[loop.token_to_col[r[1]]for k,r in prev]
            def lm():return (X*(W[:,cols].double()-W[:,eos:eos+1].double()).T).sum(1)
            before=lm();floor=before.clamp(min=0.,max=mg.FLOOR);eligible=before>0.
            coeff=gain*(e[cols].double()-e[eos].double());A=coeff[:,None]*X
            u,mathrow=mg.project(x,A[eligible],(floor-before)[eligible])
            L=A[eligible].numpy();lb=(floor-before)[eligible].numpy()
        keys=list(self.old.entries);targets=self.old.targets;old_x=torch.stack([self.old.entries[s][0]for s in keys]).double()
        real=np.array([targets.index(self.old.entries[s][1])for s in keys])
        actual_ids=[loop.token_to_col[t]for t in targets]
        rival_index=np.array([[j for j in range(5)if j!=i]for i in real])
        protect_idx=(real+1)%5 if self.arm=="sham"else real
        protect_rivals=np.array([[j for j in range(5)if j!=i]for i in protect_idx])
        def margins():
            raw=(old_x@W[:,actual_ids].double()).numpy()
            return raw
        initial=margins();ce=e[actual_ids].double().numpy()
        def info(t,r):
            rows=np.arange(len(t));m=initial[rows,t,None]-initial[rows[:,None],r];f=np.clip(m,0.,FLOOR);coef=gain*(ce[t,None]-ce[r]);return m,f,coef,m>0
        m,f,coeff,mask=info(protect_idx,protect_rivals)
        P=old_x.numpy();C,b,keep=compress(P,coeff,f-m,mask)
        J=np.concatenate([L,C]);B=np.concatenate([lb,b])
        candidate,stat=bounded_project(u,J,B)
        if self.arm in ("rival","sham"):z=candidate
        elif self.arm=="dose":z=u*stat["ratio"]
        else:z=u
        # Audit all original constraints including those removed by dominance.
        d=P@z.double().numpy();dp=m+coeff*d[:,None]
        if self.arm in ("rival","sham"):req(np.max(np.maximum(f[mask]-dp[mask],0),initial=0)<=2e-6,"all uncompressed old floors feasible")
        out=self.original(W,z,e,gain,**kw);after_all=margins()
        rowidx=np.arange(len(keys));after=after_all[rowidx,protect_idx,None]-after_all[rowidx[:,None],protect_rivals]
        if self.arm in ("rival","sham"):req(np.max(np.maximum(f[mask]-after[mask],0),initial=0)<=3e-5,"rounded all original rival floors")
        req(np.max(np.abs(after-dp),initial=0)<=3e-5*max(1.,float(np.max(np.abs(after),initial=0))),"rounded actual rival margin arithmetic")
        rm,rf,rc,rv=info(real,rival_index)
        real_after=after_all[rowidx,real,None]-after_all[rowidx[:,None],rival_index]
        real_pred=rm+rc*d[:,None];req(np.max(np.abs(real_after-real_pred),initial=0)<=3e-5*max(1.,float(np.max(np.abs(real_after),initial=0))),"true actual rival arithmetic")
        if role=="STOP" and prev:
            after_local=lm();predicted=before+A@z.double();native=before+A@x.double()
            req(not bool(eligible.any())or float((floor[eligible]-after_local[eligible]).max())<=3e-5,"local B STOP floors retained in every arm")
            req(float((after_local-predicted).abs().max())<=3e-5*max(1.,float(after_local.abs().max())),"rounded local arithmetic")
            records=[dict(source=k,target=r[1],feature_sha=sha(r[0]),eligible=bool(eligible[i]),before=float(before[i]),floor=float(floor[i]),native=float(native[i]),predicted=float(predicted[i]),after=float(after_local[i]))for i,(k,r)in enumerate(prev)]
        self.emit(dict(stage="rival_guard",credit_arm=self.arm,lesson_id=c["lesson_id"],role=role,source_epochs=list(self.old.epochs),baseline=tensor(u),candidate=tensor(candidate),local_count=len(L),compressed_indices=keep,compression_count=len(C),positive_count=int(mask.sum()),solver=stat,source_keys=keys,protect_target=[targets[i]for i in protect_idx],protect_rivals=[[targets[j]for j in rr]for rr in protect_rivals],protect_before=m.tolist(),protect_after=after.tolist(),real_before=rm.tolist(),real_after=real_after.tolist(),execution_permitted=False))
        self.emit(dict(stage="margin_guard",mode="protect",role=role,lesson_id=c["lesson_id"],target=target,ticks=list(c["ticks"]),teacher_w_before=c["w_before"],feature=tensor(x),projected=tensor(z),native_error_sha=sha(e),gain=float(gain),records=records,math=mathrow,native_update_norm=out[0],native_applied_norm=out[1],execution_permitted=False))
        if role=="ONSET":
            self.bank[source]=(x.detach().clone(),target);req(len(self.bank)<=mg.CAP,"bounded actual B prior source bank")
        return out
