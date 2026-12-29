"""Fixed current-source context ID comparator outside stable address."""
import contextlib,functools,torch
from credit import req
from ziwago.organism.trainer_handoff import data_sha256
KINDS=("signed","orthogonal")
class Frame:
    def __init__(self,contexts,kind):
        req(type(contexts)is tuple and len(contexts)==2 and len(set(contexts))==2 and all(type(x)is str and x for x in contexts)and kind in KINDS,"fixed explicit observed context vocabulary")
        self.ids=contexts;self.kind=kind
    def transform(self,res,role,context):
        req(res.shape==(64,)and res.dtype==torch.float32 and bool(torch.isfinite(res).all())and role in ("giver","receiver"),"actual source context residual")
        if context not in self.ids:return res,False
        idx=self.ids.index(context)
        start=24 if role=="giver"else 0;stop=start+24
        x=res[start:stop];n=x.norm();req(float(n)>1e-8,"actual source context block")
        q=torch.zeros_like(x)
        if self.kind=="signed":q[0]=1. if idx==0 else -1.
        else:q[idx]=1.
        out=res.clone();out[start:stop]=q*n
        req(torch.equal(out[:start],res[:start])and torch.equal(out[stop:],res[stop:])and abs(float(out.norm()-res.norm()))<2e-6,"exact noncontext blocks, same residual norm")
        return out,True

@contextlib.contextmanager
def install_frame(rt,lp,hook,frame):
    original=rt.NativeTokenScope.scope
    @contextlib.contextmanager
    @functools.wraps(original)
    def scope(s):
        with original(s):
            native=lp.mix_native;core=s.core()
            def mix(x,res,mode):
                f=s._check(core);p=f.proposal
                req(p is not None and res is p.context_residual64 and p.authority is False and p.execution_permitted is False,"actual current validated source residual")
                v,changed=frame.transform(res,p.cue.role,p.context.identity)
                y,on=native(x,v,mode)
                s._check(core)
                s.emit(dict(stage="fixed_context_frame",mode=mode,source=f.source_id,pos=f.pos,kind=frame.kind,
                    changed=changed,actual_angle=lp.ANGLE if on else 0.,applied=on,source_only=True,
                    source_context_sha=data_sha256(res),candidate_residual_sha=data_sha256(v),actual_transport_sha=data_sha256(y),
                    anchor_sha=data_sha256(p.anchor64),role=p.cue.role,context=p.context.identity))
                return y,on
            with hook(lp,"mix_native",mix):yield
    rt.NativeTokenScope.scope=scope
    try:yield
    finally:
        req(rt.NativeTokenScope.scope is scope,"fixed frame scope ownership")
        rt.NativeTokenScope.scope=original
