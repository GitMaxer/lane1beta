"""Read-only actual native branch/AMPA/comparator trace. Scope exact owner;
source markers fail closed, no persistent changes, no diagnostic stimulation.
"""
from contextlib import contextmanager
import inspect,sys
import numpy as np
import torch
from ziwago.core.neuron import USNeuronPool
from ziwago.core.dendrite import DendriticTree
from ziwago.cortex.column import CorticalColumn

def marker(fn,starttext):
    body=inspect.unwrap(fn);lines,start=inspect.getsourcelines(body)
    found=[start+i for i,v in enumerate(lines) if v.strip().startswith(starttext)]
    if len(found)!=1:raise RuntimeError('native source marker drift: '+starttext)
    return body.__code__,found[0]
def arr(v):return v.detach().cpu().contiguous().numpy().copy()

@contextmanager
def observe_actual(owner):
    if sys.gettrace() is not None:raise RuntimeError('another trace owns this thread')
    cols=tuple(owner.moe_cortex.columns); ids={id(x):i for i,c in enumerate(cols) for x in (c,c.dendrite,c.pyr)}
    tree_code,raw=marker(DendriticTree.step,'n_branch_in = raw_branch_in')
    col_code,basal=marker(CorticalColumn.step,'out = self.pyr.step(basal, g_nmda')
    pyr_code,pre=marker(USNeuronPool.step,'s = (self.v_s > theta_eff).float()')
    _,post=marker(USNeuronPool.step,'v_s_pre_reset = self.v_s')
    data={}
    def global_trace(frame,event,arg):
        if event!='call' or frame.f_code not in (tree_code,col_code,pyr_code):return None
        o=frame.f_locals.get('self');z=ids.get(id(o))
        if z is None:return None
        def local(f,ev,a):
            if ev!='line':return local
            key=(int(owner.moe_cortex.global_clock_tick),z);c=f.f_locals;row=data.setdefault(key,{})
            if f.f_code is tree_code and f.f_lineno==raw:
                row['raw_branch']=arr(c['raw_branch_in'])
            elif f.f_code is col_code and f.f_lineno==basal:
                row.update({k:arr(c[k]) for k in ('g_tree','g_ampa','g_rec','g_nmda','basal','i_ext')})
                row.update(branch_voltage=arr(o.dendrite.branch_v),branch_activity=arr(o.dendrite._last_branch_act),plateau=arr(o.dendrite._last_on).astype(bool),centered=bool(getattr(o.dendrite,'center_basal_drive',False)))
            elif f.f_code is pyr_code and f.f_lineno==pre:
                row.update(margin=arr(o.v_s-c['theta_eff']),theta=arr(c['theta_eff']),refr=arr(o.refr),energy=arr(o.energy),vd=arr(o.v_d),va=arr(o.v_a))
                row['supra']=row['margin']>0
            elif f.f_code is pyr_code and f.f_lineno==post:
                row.update(down=arr(o.down_phase_mask) if getattr(o,'enable_elif_metabolic_gate',False) else np.zeros_like(row['supra'],bool),emitted=arr(c['s']))
                if not np.array_equal(row['emitted']!=0,row['supra']&(row['refr']<=0)&~row['down']):raise RuntimeError('actual native comparator/latch identity mismatch')
            return local
        return local
    sys.settrace(global_trace)
    try:yield data
    finally:sys.settrace(None)
