"""Opt-in role-authorized local dendro-somatic transport, exact FP32 mass.
No external drive/threshold/learning changes. Only returned g_tree is locally
redistributed, after actual preceding positive leased role observations.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import math
import numpy as np
import torch
from ziwago.memory import native_knowledge_port as port
from ziwago.memory.native_role_resonance import RoleWindow
from physical_window_extension import local_method,bits
from ziwago.organism.evaluation_ownership import require_evaluation_access

MODES=('clock','observe','static','temporal','permuted')
CAP=.15

def choose_pairs(raw,history,prefix_count):
    """One common feasible transfer magnitude across three directions.
    Rank by observed raw conductance history only; permutation is fixed rotate.
    No output or hidden token access. CPU FP32 [1,N] experiment.
    """
    if raw.ndim!=2 or raw.shape[0]!=1 or raw.dtype!=torch.float32 or raw.device.type!='cpu':raise ValueError('CPU FP32 single sample')
    x=raw.detach().numpy()[0];n=len(x)
    if n<4 or not np.isfinite(x).all() or (x<0).any() or (x>8).any():raise ValueError('invalid native g_tree')
    if not 2<=prefix_count<=len(history):return (),0.
    h=np.asarray(history,dtype=np.float64)
    if h.shape!=(len(history),n) or not np.isfinite(h).all():raise ValueError('history shape')
    static=h[:prefix_count].mean(0)
    recent=h[-min(4,len(h)):];t=np.linspace(-1,1,len(recent))
    temporal=(recent*t[:,None]).sum(0)
    dirs=(static,temporal,np.roll(temporal,n//3+1));pairs=[]
    for score in dirs:
        if np.ptp(score)<=1e-10:return (),0.
        receivers=np.flatnonzero(x<8);donors=np.flatnonzero(x>0)
        if not len(receivers) or not len(donors):return (),0.
        r=int(receivers[np.argmax(score[receivers])]);d=int(donors[np.argmin(score[donors])])
        if r==d or score[r]-score[d]<=1e-10:return (),0.
        pairs.append((d,r))
    amount=min(CAP*float(np.linalg.norm(x.astype(np.float64))),*(CAP*float(x[d]) for d,r in pairs),*(8.-float(x[r]) for d,r in pairs))
    # Use one power-of-two quantum at least one ulp of every affected post
    # value. A representable increment and exact FP64 pair mass are checked
    # before allowing it to reach the original Pyr.step.
    maxv=max(float(x[i]) for p in pairs for i in p)+amount
    if amount<=0:return (),0.
    quantum=math.ldexp(1.0,math.frexp(maxv)[1]-24)
    amount=math.floor(amount/quantum)*quantum
    if amount<=0:return (),0.
    for d,r in pairs:
        a,b=float(x[d]),float(x[r]);aa=float(np.float32(a-amount));bb=float(np.float32(b+amount))
        if a-aa!=amount or bb-b!=amount or aa<0 or bb>8 or a+b!=aa+bb:return (),0.
    return tuple(pairs),amount

def redistribute(raw,history,prefix_count,mode):
    if mode not in MODES:raise ValueError('mode')
    pairs,amount=choose_pairs(raw,history,prefix_count)
    if mode in ('clock','observe') or not amount:return raw,amount,0.,pairs
    d,r=pairs[('static','temporal','permuted').index(mode)]
    y=raw.clone();y[0,d]-=amount;y[0,r]+=amount
    if math.fsum(y[0].tolist())!=math.fsum(raw[0].tolist()) or (y<0).any() or (y>8).any():raise RuntimeError('not exactly conserved')
    return y,amount,amount,pairs

@dataclass(frozen=True)
class Receipt:
    tick:int;zone:int;position:int;role:str|None;record:str|None;eligible:bool;prefix_count:int
    raw:object;drive:object;basal:object;apical:object;threshold:object;margin:object;spikes:object
    comparator:tuple;proposed_mass:float;applied_mass:float;total:float;after_total:float

@contextmanager
def native_gate(owner,rows,*,mode='observe',boundary=4,limit=8):
    if mode not in MODES or not 1<=boundary<limit<=16:raise ValueError('window')
    with ExitStack() as stack:
        for z,col in enumerate(owner.moe_cortex.columns):
            tree,pyr=col.dendrite,col.pyr;old_tree,old_pyr=tree.step,pyr.step
            state=dict(window=None,history=[],prefix_count=0,pending=None)
            def tstep(*args,_old=old_tree,_z=z,_s=state,**kw):
                raw=_old(*args,**kw)
                w=port._WINDOW.get()
                if not isinstance(w,RoleWindow) or w.session.owner is not owner:return raw
                require_evaluation_access(owner)
                if owner.learning_enabled or owner._evaluation_depth<=0 or w.session.mode!='CB':raise RuntimeError('not read-only CB')
                tick=int(owner.moe_cortex.global_clock_tick);elapsed=tick-w.start
                if not 1<=elapsed<=limit:raise RuntimeError('outside admitted clock')
                if _s['window'] is not w:_s.update(window=w,history=[],prefix_count=0,pending=None)
                if _s['pending'] is not None:raise RuntimeError('duplicate dendrite before pyr')
                ds=[v for v in w.delivered if v['tick']==tick and v['zone']==_z and v['dose']>0]
                if len(ds)>1:raise RuntimeError('ambiguous native delivered lane')
                d=ds[0] if ds else None
                qualified=bool(d and any(v['zone']==_z and v['role']==d['kind'] and v['record']==d['record'] and v['geometry']==d['geometry'] for v in w.readout))
                if d and not qualified:raise RuntimeError('unauthorized conductance source')
                changed=raw;proposal=applied=0.
                if qualified and elapsed>boundary and _s['prefix_count']>=2:
                    changed,proposal,applied,_=redistribute(raw,_s['history'],_s['prefix_count'],mode)
                if qualified:
                    _s['history'].append(raw[0].detach().cpu().numpy().copy())
                    if elapsed<=boundary:_s['prefix_count']+=1
                _s['pending']=(tick,w.position,d,qualified,bits(raw),bits(changed),proposal,applied,math.fsum(raw[0].tolist()),math.fsum(changed[0].tolist()),_s['prefix_count'])
                return changed
            def pstep(*args,_old=old_pyr,_s=state,_z=z,**kw):
                p=_s['pending']
                if p is None:return _old(*args,**kw)
                _s['pending']=None
                # The native summary is a diagnostic only, and reports the
                # actual hard comparator before metabolic/refractory latches.
                kw['capture_refractory_dwell']=True
                basal=args[0] if args else kw['g_ampa'];apical=args[1] if len(args)>1 else kw['g_nmda']
                a,b=bits(basal),bits(apical);out=_old(*args,**kw)
                tick,pos,d,q,raw,drive,prop,applied,total,after,c=p
                summary=out.refractory_dwell_summary
                if summary is None:raise RuntimeError('native comparator receipt missing')
                comp=tuple(sorted((k,v) for k,v in summary.items() if isinstance(v,(int,float,bool))))
                rows.append(Receipt(tick,_z,pos,d['kind'] if d else None,d['record'] if d else None,q,c,raw,drive,a,b,bits(out.theta_eff),bits(out.v_s_pre_reset-out.theta_eff),bits(out.s),comp,prop,applied,total,after))
                return out
            stack.enter_context(local_method(tree,'step',tstep));stack.enter_context(local_method(pyr,'step',pstep))
        yield
