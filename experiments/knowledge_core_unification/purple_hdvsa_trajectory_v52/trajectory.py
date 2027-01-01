"""Experimental train-only physical context trajectory. No teacher/answer data."""
import contextlib, math
import torch
from torch.nn import functional as F
MODES=("repeat","context","sham")
ANGLE=.65
def require(ok,why):
    if not ok: raise RuntimeError(why)
def vectors(q,residual,mode):
    require(mode in MODES and q.shape==residual.shape==(64,) and q.dtype==residual.dtype==torch.float32 and bool(torch.isfinite(q).all() and torch.isfinite(residual).all()),"valid actual source vectors")
    n=q.norm();require(float(n)>1e-8,"nonzero anchor")
    u=q/n
    t=residual-torch.dot(residual,u)*u
    z=torch.zeros_like(u);z[int(u.abs().argmin())]=1
    z=z-torch.dot(z,u)*u
    require(float(t.norm())>1e-6 and float(z.norm())>1e-6,"nondegenerate tangent")
    t=F.normalize(t,dim=0);z=F.normalize(z,dim=0)
    require(abs(float(torch.dot(t,z)))<.999,"independent sham")
    if mode=="repeat":return q
    v=t if mode=="context" else z
    out=F.normalize(math.cos(ANGLE)*u+math.sin(ANGLE)*v,dim=0)*n
    require(abs(float(torch.dot(F.normalize(out,dim=0),u))-math.cos(ANGLE))<2e-6 and abs(float(out.norm()-n))<2e-6*max(1.,float(n)),"equal-angle, equal-norm")
    return out

@contextlib.contextmanager
def hook(obj,name,fn):
    had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
    try:yield
    finally:
        if had:setattr(obj,name,old)
        else:delattr(obj,name)

def proposal(core,writer,query,q):
    # Source-only. No fact/trace/teacher payload or expected response.
    if query.lease is None or query.selected is None or query.source_scope is None or query.event is None:return None
    if writer.current_event is not query.event or writer.current_receipt is not query.receipt:return None
    d=query.selected
    if not d.authority or d.receipt is None or d.vector is not q:return None
    found=[v for x,v in query.proposals if x is d]
    if len(found)!=1:return None
    p=query.source_scope.resolve_selected(core,q)
    if p is not found[0] or not query.source_scope.validate_current(core,p):return None
    return p

@contextlib.contextmanager
def training_trajectory(core,writer,query,mode,ledger):
    """Call the actual native preparation entrypoint, preserving original motor and q.
    For every training lesson spend exactly two additional preparation ticks.
    Unsupported source uses repeated q in all three modes; never use a foreign cue.
    """
    require(mode in MODES,"unknown arm")
    seq=core._prepare_language_sequence;step=core._single_tick_cortical_step
    def prepare(q,poles=None,**kwargs):
        require(kwargs.get("fast") is True and kwargs.get("hippocampal_learning_override") is True and len(poles)==1 and poles[0] is q,"actual native training sequence")
        p=proposal(core,writer,query,q)
        pulse=vectors(q,p.context_residual64,mode) if p is not None else q
        planned=[q,pulse,q]
        motor=F.normalize(torch.roll(q,shifts=1,dims=-1),p=2,dim=-1)
        expected=[*planned,motor];seen=[];before=int(core.chemistry.tick)
        def physical(x,*args,**kw):
            i=len(seen);require(i<len(expected) and torch.equal(x,expected[i]),"actual ordered preparation")
            if p is not None:require(query.source_scope.validate_current(core,p),"current source before actual tick")
            start=int(core.chemistry.tick);r=step(x,*args,**kw)
            require(int(core.chemistry.tick)==start+1,"real single tick")
            seen.append({"anchor":bool(torch.equal(x,q)),"norm":float(x.norm()),"cosine":float(torch.dot(F.normalize(x,dim=0),F.normalize(q,dim=0)))})
            return r
        with hook(core,"_single_tick_cortical_step",physical):r=seq(q,planned,**kwargs)
        require(len(seen)==4 and int(core.chemistry.tick)-before==4,"equal physical preparation budget")
        require(p is None or query.source_scope.validate_current(core,p),"source remains current")
        ledger.append({"source":query.event.source_id if query.event is not None else None,"authorized":p is not None,"mode":mode,"ticks":4,"inputs":seen})
        return r
    with hook(core,"_prepare_language_sequence",prepare):yield
