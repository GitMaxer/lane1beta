"""Fixed typed facet context gain; exact original authority and scope machinery."""
import contextlib,functools,math
import torch
from torch.nn import functional as F
import facet_source as fs
from facet_transport import ContextTransport as Original
from transport import valid,require,digest,temporary
def mix_dose(x,residual,angle):
 require(angle in (.0625,.125,.1875) and valid(x) and valid(residual),'fixed validated context dose')
 norm=x.norm();u=x/norm;t=residual.detach()-torch.dot(residual.detach(),u)*u
 if float(t.norm())<=1e-6:return x,False
 t=F.normalize(t,dim=0);y=F.normalize(math.cos(angle)*u+math.sin(angle)*t,dim=0)*norm
 require(valid(y) and abs(float(torch.dot(F.normalize(y,dim=0),u))-math.cos(angle))<2e-6,'angular transport')
 return y,True
class ContextTransport(Original):
    def __init__(self,controller,mode,emit):
        require(mode in ('low','high'),'fixed dose arm')
        self.dose_arm=mode
        super().__init__(controller,'context',emit)
    def dose_for(self,event):
        scope=fs.scope(event);require(scope in (fs.IDENTITY,fs.BADGE),'actual observed facet required')
        return .125 if scope==fs.IDENTITY else (.0625 if self.dose_arm=='low'else .1875)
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
                    current,reason=self._current();y=x;applied=False;actual_angle=0.0
                    if current is not None:
                        d,r=current;dose=self.dose_for(c.event);y,applied=mix_dose(x,r,dose);actual_angle=dose if applied else 0.
                    encoded=old_transmit(y)
                    self.emit(dict(stage='context_transport',mode=self.mode,applied=applied,reason=reason,source=c.event.source_id if c.event else None,selected_row=c.selected.receipt.row if c.selected else None,stable_query=digest(c.selected.vector)if c.selected else None,context_residual=digest(current[1])if current else None,native_mesh=digest(x),transported_mesh=digest(y),actual_transmitted=digest(encoded),angle=actual_angle,facet_scope=fs.scope(c.event) if c.event is not None else None,dose_arm=self.dose_arm,authority_created=False,execution_permitted=False))
                    return encoded
                try:
                    with temporary(core,'_transmit_temporal_vector',transmit):out=old_components(*a,**kw)
                    require(calls==1,'missing native transmission call')
                    return out
                finally:self.in_token=False
            with temporary(c,'end_query',end_query),temporary(c,'cleanup',cleanup),temporary(core,'_language_token_components',components):
                with c.scope(training=training):yield
        finally:self.captures.clear();self.active=False
