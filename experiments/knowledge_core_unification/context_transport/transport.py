"""Detached disposable-owner token-Mesh context transport; never a row/teacher authority."""
import contextlib, functools, hashlib, inspect, math
from pathlib import Path
import torch
from torch.nn import functional as F

FLAT_SHA='65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30'
CONTROLLER_SHA='d7a7401cd25bc2d74dd19b128b13a63873863f98fce44e926c9d6e6252f09b85'
SUPPORT_SHA='84e4120cf75a364f5ee87c39d43919bcf5ff294e737fa779ad1250d8d91300d7'
ANGLE=0.125

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha_file(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(t): return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
def valid(t): return isinstance(t,torch.Tensor) and t.dtype==torch.float32 and t.device.type=='cpu' and t.shape==(64,) and bool(torch.isfinite(t).all()) and float(t.norm())>1e-8

def mix_native(x,residual,mode='context'):
    """Fixed angular tangent rotation on actual unencoded native Mesh state.
    No amplitude change, no response ID, no additional decode pathway.
    Sham is deterministic context-independent reference direction of same angle,
    projected into the actual state's tangent space. Degenerate real refuses.
    """
    require(mode in ('context','sham'),'mode')
    require(valid(x) and valid(residual),'invalid native transport vector')
    norm=x.norm();u=x/norm
    if mode=='sham':
        r=torch.zeros_like(u);r[int(u.abs().argmin())]=1.
    else:r=residual.detach()
    t=r-torch.dot(r,u)*u
    if float(t.norm())<=1e-6:return x,False
    t=F.normalize(t,dim=0)
    y=F.normalize(math.cos(ANGLE)*u+math.sin(ANGLE)*t,dim=0)*norm
    require(valid(y) and abs(float(torch.dot(F.normalize(y,dim=0),u))-math.cos(ANGLE))<2e-6,'angular transport')
    return y,True

@contextlib.contextmanager
def temporary(obj,name,value):
    had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,value)
    try:yield
    finally:
        if had:setattr(obj,name,old)
        else:delattr(obj,name)

class ContextTransport:
    """Wrap an existing exact stable_role controller, a single disposable owner.
    Only actual issued read row + two current input occurrences allow context.
    OFF delegates unchanged; no hooks installed by this add-on. During cold
    acquisition, no current read row means no context transport yet.
    """
    def __init__(self,controller,mode,emit):
        require(mode in ('off','context','sham'),'mode')
        self.controller=controller;self.core=controller.core;self.mode=mode;self.emit=emit
        self.captures=[];self.active=False;self.in_token=False
        require(controller.mode=='stable_role','requires stable role anchor, not role-neutral control')
        if mode!='off':
            import role_support_candidate as sc
            from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
            require(sha_file(inspect.getsourcefile(type(self.core)))==FLAT_SHA,'exact core source required')
            require(sha_file(inspect.getsourcefile(type(controller)))==CONTROLLER_SHA,'exact stable role controller required')
            require(sha_file(sc.__file__)==SUPPORT_SHA,'exact source geometry required')
            self.sc=sc;self.decoder=_GPT2_BYTE_DECODER
    @property
    def writer(self):return self.controller.writer
    @property
    def lease(self):return self.controller.lease
    @property
    def emit(self):return self.controller.emit
    @emit.setter
    def emit(self,value):self.controller.emit=value
    def _both(self):
        c=self.controller;event=c.event;receipt=c.receipt;w=c.writer
        if event is None or receipt is None or event.status!='witnessed' or len(event.occurrences)!=2:return None
        if event.selected() is None:return None
        matches=[w.receipts.get((event.source_id,o))for o in event.occurrences]
        if any(r is None or not w.registry.current(r) or r.raw!=event.raw or r.source_id!=event.source_id or r.revision!=event.revision or (r.start,r.end)!=(o.start,o.end) or r.role!=o.role or r.identity!=o.literal or r.scope!=receipt.scope or r.source_class!=receipt.source_class for o,r in zip(event.occurrences,matches)):return None
        if not any(r is receipt for r in matches):return None
        return tuple(matches)
    def _capture(self,q,decision):
        c=self.controller;both=self._both()
        if not decision.authority or decision.receipt is None or both is None:return
        require(len(self.captures)<32,'context capture budget')
        _,g=self.sc.address(self.core,c.event,c.prompt_ids,q,self.decoder,c.receipt,c.writer.registry,sham=False)
        r=g['residual'].detach().clone();require(valid(r),'actual contextual source residual')
        self.captures.append((decision,both,r))
    def _current(self):
        c=self.controller;d=c.selected
        if d is None:return None,'no_selected_source_row'
        found=[(both,r)for old,both,r in self.captures if old is d]
        if len(found)!=1:return None,'no_exact_context_capture'
        both,r=found[0];current=self._both()
        if current is None or any(a is not b for a,b in zip(both,current)):return None,'context_authority_revoked'
        row,_,reason=c.lease.resolve(c.ro,d.vector,d.receipt)
        if row!=d.receipt.row:return None,'row_refused:'+reason
        return (d,r),'current_source_and_context'
    @contextlib.contextmanager
    def scope(self,training=False):
        require(not self.active,'nested transport scope')
        self.active=True;c=self.controller;core=self.core
        try:
            if self.mode=='off':
                with c.scope(training=training):yield
                return
            old_end=c.end_query;old_cleanup=c.cleanup;old_components=core._language_token_components
            def end_query(*a,**kw):
                self.captures.clear();return old_end(*a,**kw)
            def cleanup(q,*a,**kw):
                out=old_cleanup(q,*a,**kw)
                require(c.decisions and out[0] is c.decisions[-1].vector,'actual cleanup provenance')
                self._capture(q,c.decisions[-1]);return out
            @functools.wraps(old_components)
            def components(*a,**kw):
                require(not self.in_token,'nested token component')
                self.in_token=True;old_transmit=core._transmit_temporal_vector;calls=0
                def transmit(x):
                    nonlocal calls
                    calls+=1;require(calls==1,'unexpected multiple native transmission calls')
                    current,reason=self._current();y=x;applied=False
                    if current is not None:
                        d,r=current;y,applied=mix_native(x,r,self.mode)
                    encoded=old_transmit(y)
                    self.emit(dict(stage='context_transport',mode=self.mode,applied=applied,reason=reason,source=c.event.source_id if c.event else None,selected_row=c.selected.receipt.row if c.selected else None,stable_query=digest(c.selected.vector)if c.selected else None,context_residual=digest(current[1])if current else None,native_mesh=digest(x),transported_mesh=digest(y),actual_transmitted=digest(encoded),angle=ANGLE if applied else 0.,authority_created=False,execution_permitted=False))
                    return encoded
                try:
                    with temporary(core,'_transmit_temporal_vector',transmit):out=old_components(*a,**kw)
                    require(calls==1,'missing native transmission call')
                    return out
                finally:self.in_token=False
            with temporary(c,'end_query',end_query),temporary(c,'cleanup',cleanup),temporary(core,'_language_token_components',components):
                with c.scope(training=training):yield
        finally:self.captures.clear();self.active=False
