"""CPU forensic observer on the exact native comparator and latch boundary.
No code rewrite or current/threshold changes. Fails closed if source markers
or tracing ownership drift. Raw tensors remain transient inside caller.
"""
import inspect,sys,torch
from physical_window_extension import bits

def trace_step(fn,*args,**kwargs):
    if sys.gettrace() is not None:raise RuntimeError('existing trace owner')
    raw=inspect.unwrap(fn);code=raw.__code__;lines,start=inspect.getsourcelines(raw)
    def marker(text):
        x=[start+i for i,v in enumerate(lines) if v.strip()==text]
        if len(x)!=1:raise RuntimeError('native comparator marker changed')
        return x[0]
    before=marker('s = (self.v_s > theta_eff).float() * (self.refr <= 0).float()')
    after=marker('v_s_pre_reset = self.v_s');seen={};owner=fn.__self__
    def trace_local(frame,event,arg):
        if event=='line' and frame.f_lineno==before:
            if 'margin' in seen:raise RuntimeError('duplicate comparator')
            c=frame.f_locals
            seen.update(margin=bits(owner.v_s-c['theta_eff']),threshold=bits(c['theta_eff']),refr=bits(owner.refr),energy=bits(owner.energy),supra=bits(c['refractory_dwell_raw_supra']),finite=bits(c['refractory_dwell_finite']))
        elif event=='line' and frame.f_lineno==after:
            if 'post_latch' in seen:raise RuntimeError('duplicate latch')
            down=owner.down_phase_mask if getattr(owner,'enable_elif_metabolic_gate',False) else torch.zeros_like(owner.refr,dtype=torch.bool)
            seen.update(down=bits(down),post_latch=bits(frame.f_locals['s']))
        return trace_local
    def global_trace(frame,event,arg):
        if event=='call' and frame.f_code is code and frame.f_locals.get('self') is owner:return trace_local
        return None
    kwargs['capture_refractory_dwell']=True
    sys.settrace(global_trace)
    try:out=fn(*args,**kwargs)
    finally:sys.settrace(None)
    if len(seen)!=8:raise RuntimeError('missing comparator boundaries')
    return out,seen
