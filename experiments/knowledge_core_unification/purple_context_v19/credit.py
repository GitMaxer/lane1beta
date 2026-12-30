"""Wave-committed canonical source/position protected credit, train only."""
from dataclasses import dataclass
import math
import torch

MODES=("stock","hard","dose")
def req(x,m):
    if not x: raise RuntimeError(m)
def direction(x,anchors,mode):
    req(mode in MODES and x.ndim==1 and x.dtype==torch.float32 and bool(torch.isfinite(x).all()) and float(x.norm())>0,"valid actual read")
    if anchors:
        a=torch.stack(anchors).double()
        _,s,v=torch.linalg.svd(a,full_matrices=False)
        basis=v[s>1e-5]
        z=(x.double()-basis.T@(basis@x.double())).to(x)
    else:
        basis=x.new_zeros((0,len(x)));z=x
    rr=float(z.norm()/x.norm());req(0<=rr<=1.00001,"residual ratio")
    d=min(1.,rr)
    scale=1. if d<=1e-8 else min(3.,1/(d*d),1.5/d)
    y=x if mode=="stock" else z*scale if mode=="hard" else x*float(z.norm()*scale/x.norm())
    req(bool(torch.isfinite(y).all()) and float(y.norm()/x.norm())<=1.500003,"bounded actual credit norm")
    return y,dict(rank=int(len(basis)),ratio=rr,scale=scale,norm_ratio=float(y.norm()/x.norm()),leverage=float(x@y)/float(x@x))

@dataclass(frozen=True)
class Anchor:
    key:tuple
    source:str
    target:int
    read:torch.Tensor

class Bank:
    def __init__(self,cap=32):
        req(type(cap)is int and 1<=cap<=128,"bounded bank")
        self.cap=cap;self.active={};self.pending={};self.closed=False
    def propose(self,key,source,target,read,qualified):
        req(not self.closed and isinstance(key,tuple)and len(key)==7 and type(key[-1])is int and 0<=key[-1]<512 and type(target)is int and 0<=target<50257,"canonical actual source position")
        req(type(source)is str and source and read.ndim==1 and bool(torch.isfinite(read).all()),"valid actual anchor")
        old=self.active.get(key)or self.pending.get(key)
        if old is not None:
            req(old.target==target,"same canonical source/position has contradictory teacher")
            return "existing"
        if not qualified:return "not_qualified"
        if len(self.active)+len(self.pending)>=self.cap:return "cap"
        req(float(read.norm())>0,"nonzero qualified read")
        self.pending[key]=Anchor(key,source,target,(read.detach()/read.norm()).clone())
        return "pending"
    def select(self,target,current):
        req(not self.closed,"closed credit bank")
        return [v.read for v in self.active.values()if v.target!=target and current(v)]
    def commit(self,qualified_capture):
        req(not self.closed,"closed credit bank")
        kept=0
        for key,a in self.pending.items():
            if qualified_capture(a):self.active[key]=a;kept+=1
        refused=len(self.pending)-kept;self.pending.clear()
        return dict(admitted=kept,refused=refused,active=len(self.active))
    def close(self):
        self.active.clear();self.pending.clear();self.closed=True

class NativeCredit:
    def __init__(self,core,writer,query,mode):
        import ziwago.cortex.spiking_language as sl
        req(mode in MODES,"explicit credit mode")
        self.core=core;self.writer=writer;self.query=query;self.mode=mode;self.loop=core.spiking_language_loop
        self.original=sl._update_projector;self.bank=Bank();self.records=[];self.scope=None;self.wave_start=None
    def current(self,a):
        r=self.writer.receipts.get(a.source)
        if r is None or not all(self.writer.registry.current(x)for x in r):return False
        # Independent current fact permit checked without exposing a response.
        st,p=self.writer.qualify_fact(a.source)
        try:return p is not None and self.writer.current_fact(a.source,p)
        finally:
            if p is not None:self.writer.fact_registry.release(p)
    def begin_wave(self,scope):
        req(self.scope is None and not self.bank.pending,"single current wave")
        self.scope=scope;self.wave_start=self.writer.fact_bank.epoch
    def call(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope is not None else None
        req(c is not None and W is self.loop.w_projector and x.ndim==e.ndim==1 and W.shape==(len(x),len(e)),"actual native teacher projector")
        req(kw.get("optimizer","sgd")=="sgd" and kw.get("weight_decay",0.)==0. and math.isfinite(float(gain)) and gain>=0.,"native SGD, no decay")
        target=c["target"];col=self.loop.token_to_col[target]
        req(bool(torch.isfinite(e).all()) and torch.count_nonzero(e>0).item()==1 and int(e.argmax())==col,"native own teacher error")
        q=self.query;event=q.event;ss=q.source_scope
        req(event is not None and event.split=="train" and self.writer.current_event is event and ss is not None and len(ss._selected)==1,"actual current source")
        obj,p,_=ss._selected[0]
        req(ss.resolve_selected(self.core,obj)is p and ss.validate_current(self.core,p)and p.cue is q.receipt and p.context is q.context,"actual selected qualified source object")
        req(c["lesson_id"].endswith("-"+event.source_id),"teacher/source chronology")
        key=(*p.cue.key,p.context.identity,p.operation,c["position"])
        candidate_anchors=self.bank.select(target,self.current)
        # Native feature-space unit directional protection, never applied at read time.
        y,rec=direction(x,candidate_anchors,self.mode)
        A=torch.stack(candidate_anchors)if candidate_anchors else None
        before=A@W if A is not None else None
        ret=self.original(W,y,e,gain,**kw)
        after=A@W if A is not None else None
        post=x@W;value=float(post[col]);other=post.clone();other[col]=-torch.inf
        qualified=value>float(other.max())
        admission=self.bank.propose(key,event.source_id,target,x,qualified)
        rec.update(source=event.source_id,pos=c["position"],teacher=target,protected=len(candidate_anchors),admission=admission,local_qualified=qualified,active=len(self.bank.active),pending=len(self.bank.pending),drift=float((after-before).abs().max())if A is not None else 0.,applied=float(ret[1]))
        self.records.append(rec)
        return ret
    def finish_wave(self,trace_events):
        req(self.scope is not None and len(trace_events)==self.writer.fact_bank.epoch-self.wave_start,"actual completed writer wave")
        captured={}
        for ev in trace_events:
            sid=ev["source"];req(sid not in captured,"duplicate true source trace");captured[sid]=tuple(ev["actual_training_target_ids"])
        def qualifies(a):
            p=captured.get(a.source)
            return p is not None and a.key[-1]<len(p) and p[a.key[-1]]==a.target and self.current(a)
        r=self.bank.commit(qualifies);self.scope=None;self.wave_start=None
        return r
