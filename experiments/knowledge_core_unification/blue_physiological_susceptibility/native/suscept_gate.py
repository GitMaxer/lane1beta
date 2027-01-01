"""Opt-in role-authorized local dendro-somatic transport, exact FP32 mass.
No external drive/threshold/learning changes. Only returned g_tree is locally
redistributed, after actual preceding positive leased role observations.
"""
from contextlib import contextmanager, ExitStack
from comparator_observer import trace_step
from causal_schedule import array
from dataclasses import dataclass
import math
import numpy as np
import torch
from ziwago.memory import native_knowledge_port as port
from ziwago.memory.native_role_resonance import RoleWindow
from physical_window_extension import local_method,bits
from ziwago.organism.evaluation_ownership import require_evaluation_access

MODES=('clock','observe','static','temporal','permuted','susceptibility')
CAP=.15

PAIR_LIMIT=16

def choose_pairs(raw,history,prefix_count,prior=None):
    """Up to 16 disjoint donor/receiver pairs per direction. Each ordinal
    pair has exactly the same quantized transfer across the three directions.
    Rejected ordinals are jointly omitted, never selected independently.
    """
    if raw.ndim!=2 or raw.shape[0]!=1 or raw.dtype!=torch.float32 or raw.device.type!='cpu':raise ValueError('CPU FP32 single sample')
    x=raw.detach().numpy()[0];n=len(x)
    if n<4 or not np.isfinite(x).all() or (x<0).any() or (x>8).any():raise ValueError('invalid native g_tree')
    if not 2<=prefix_count<=len(history):return (),()
    h=np.asarray(history,dtype=np.float64)
    if h.shape!=(len(history),n) or not np.isfinite(h).all():raise ValueError('history shape')
    static=h[:prefix_count].mean(0);recent=h[-min(4,len(h)):];t=np.linspace(-1,1,len(recent))
    temporal=(recent*t[:,None]).sum(0);dirs=[static,temporal,np.roll(temporal,n//3+1)];groups=[]
    eligible=None
    if prior is not None:
        margin,refr,down,finite=prior
        if any(np.asarray(v).shape!=(n,) for v in prior):raise ValueError('prior tissue shape')
        eligible=(refr<=0)&(~down)&finite&(margin<0)&np.isfinite(margin)
        if eligible.sum()<2:return (),()
        dirs.append(np.where(eligible,margin,-1e10))
    for idir,score in enumerate(dirs):
        if np.ptp(score)<=1e-10:return (),()
        pairs=[];used=set()
        for _ in range(min(PAIR_LIMIT,n//2)):
            receivers=[i for i in range(n) if x[i]<8 and i not in used and (idir!=3 or eligible[i])];donors=[i for i in range(n) if x[i]>0 and i not in used and (idir!=3 or eligible[i])]
            if not receivers or not donors:break
            r=max(receivers,key=lambda i:(score[i],-i));d=min(donors,key=lambda i:(score[i],i))
            if r==d or score[r]-score[d]<=1e-10:break
            pairs.append((d,r));used.update((d,r))
        groups.append(pairs)
    common=min(map(len,groups));result=[];amounts=[]
    for ordinal in range(common):
        pairs=tuple(g[ordinal] for g in groups)
        amount=min(CAP*float(np.linalg.norm(x.astype(np.float64)))/max(common,1),*(CAP*float(x[d]) for d,r in pairs),*(8.-float(x[r]) for d,r in pairs))
        if amount<=0:continue
        maxv=max(float(x[i]) for p in pairs for i in p)+amount
        quantum=math.ldexp(1.0,math.frexp(maxv)[1]-24);amount=math.floor(amount/quantum)*quantum
        if amount<=0:continue
        ok=True
        for d,r in pairs:
            a,b=float(x[d]),float(x[r]);aa=float(np.float32(a-amount));bb=float(np.float32(b+amount))
            if a-aa!=amount or bb-b!=amount or aa<0 or bb>8 or a+b!=aa+bb:ok=False;break
        if ok:result.append(pairs);amounts.append(amount)
    return tuple(result),tuple(amounts)

def redistribute(raw,history,prefix_count,mode,prior=None):
    if mode not in MODES:raise ValueError('mode')
    groups,amounts=choose_pairs(raw,history,prefix_count,prior);amount=math.fsum(amounts)
    if mode in ('clock','observe') or not amount:return raw,amount,0.,groups
    k=('static','temporal','permuted','susceptibility').index(mode);y=raw.clone();used=set()
    for pairs,v in zip(groups,amounts,strict=True):
        d,r=pairs[k]
        if d in used or r in used:raise RuntimeError('overlapping pairs')
        used.update((d,r));y[0,d]-=v;y[0,r]+=v
    if math.fsum(y[0].tolist())!=math.fsum(raw[0].tolist()) or (y<0).any() or (y>8).any():raise RuntimeError('not exactly conserved')
    if math.fsum(abs(float(a)-float(b)) for a,b in zip(raw[0],y[0],strict=True))!=2*amount:raise RuntimeError('per-pair amount drift')
    return y,amount,amount,groups

@dataclass(frozen=True)
class Receipt:
    tick:int;zone:int;position:int;role:str|None;record:str|None;eligible:bool;prefix_count:int
    raw:object;drive:object;basal:object;apical:object;threshold:object;margin:object;spikes:object
    comparator:tuple;proposed_mass:float;applied_mass:float;total:float;after_total:float;proposed_pairs:int;applied_pairs:int;applied_vector:tuple;actual_margin:object;refr:object;energy:object;down:object;supra:object;finite:object;post_latch:object;error:object;plateau:object;branch:object;vd:object;centered:bool

@contextmanager
def native_gate(owner,rows,*,mode='observe',boundary=4,limit=8):
    if mode not in MODES or not 1<=boundary<limit<=16:raise ValueError('window')
    with ExitStack() as stack:
        for z,col in enumerate(owner.moe_cortex.columns):
            tree,pyr=col.dendrite,col.pyr;old_tree,old_pyr=tree.step,pyr.step
            state=dict(window=None,history=[],prefix_count=0,pending=None,prior=None)
            def tstep(*args,_old=old_tree,_z=z,_s=state,_tree=tree,**kw):
                raw=_old(*args,**kw)
                w=port._WINDOW.get()
                if not isinstance(w,RoleWindow) or w.session.owner is not owner:return raw
                require_evaluation_access(owner)
                if owner.learning_enabled or owner._evaluation_depth<=0 or w.session.mode!='CB':raise RuntimeError('not read-only CB')
                tick=int(owner.moe_cortex.global_clock_tick);elapsed=tick-w.start
                if not 1<=elapsed<=limit:raise RuntimeError('outside admitted clock')
                if _s['window'] is not w:_s.update(window=w,history=[],prefix_count=0,pending=None,prior=None)
                if _s['pending'] is not None:raise RuntimeError('duplicate dendrite before pyr')
                ds=[v for v in w.delivered if v['tick']==tick and v['zone']==_z and v['dose']>0]
                if len(ds)>1:raise RuntimeError('ambiguous native delivered lane')
                d=ds[0] if ds else None
                qualified=bool(d and any(v['zone']==_z and v['role']==d['kind'] and v['record']==d['record'] and v['geometry']==d['geometry'] for v in w.readout))
                if d and not qualified:raise RuntimeError('unauthorized conductance source')
                changed=raw;proposal=applied=0.;group_count=0;transfer_vector=()
                if qualified and elapsed>boundary and _s['prefix_count']>=2 and _s['prior'] is not None:
                    changed,proposal,applied,groups=redistribute(raw,_s['history'],_s['prefix_count'],mode,_s['prior']);group_count=len(groups)
                    if applied>0:
                        k=('static','temporal','permuted','susceptibility').index(mode);transfer_vector=tuple(float(raw[0,g[k][0]])-float(changed[0,g[k][0]]) for g in groups)
                        if math.fsum(transfer_vector)!=applied:raise RuntimeError('actual ordinal amount mismatch')
                if qualified:
                    _s['history'].append(raw[0].detach().cpu().numpy().copy())
                    if elapsed<=boundary:_s['prefix_count']+=1
                _s['pending']=(tick,w.position,d,qualified,bits(raw),bits(changed),proposal,applied,math.fsum(raw[0].tolist()),math.fsum(changed[0].tolist()),_s['prefix_count'],group_count,transfer_vector,bits(_tree._last_on),bits(_tree._last_branch_act),bool(getattr(_tree,'center_basal_drive',False)))
                return changed
            def pstep(*args,_old=old_pyr,_s=state,_z=z,**kw):
                p=_s['pending']
                if p is None:return _old(*args,**kw)
                _s['pending']=None
                # The native summary is a diagnostic only, and reports the
                # actual hard comparator before metabolic/refractory latches.
                kw['capture_refractory_dwell']=True
                basal=args[0] if args else kw['g_ampa'];apical=args[1] if len(args)>1 else kw['g_nmda']
                a,b=bits(basal),bits(apical);out,phys=trace_step(_old,*args,**kw)
                tick,pos,d,q,raw,drive,prop,applied,total,after,c,gc,tv,plateau,branch,centered=p
                summary=out.refractory_dwell_summary
                if summary is None:raise RuntimeError('native comparator receipt missing')
                comp=tuple(sorted((k,v) for k,v in summary.items() if isinstance(v,(int,float,bool))))
                if int(array(phys['supra']).sum())!=summary['supra_count'] or int((array(phys['supra'])&(array(phys['refr'])>0)).sum())!=summary['refractory_blocked_supra_count'] or int((array(phys['supra'])&array(phys['down'])).sum())!=summary['metabolic_blocked_supra_count']:
                    raise RuntimeError('exact comparator observer disagrees with native summary')
                if q:_s['prior']=tuple(array(phys[k])[0].copy() for k in ('margin','refr','down','finite'))
                rows.append(Receipt(tick,_z,pos,d['kind'] if d else None,d['record'] if d else None,q,c,raw,drive,a,b,bits(out.theta_eff),bits(out.v_s_pre_reset-out.theta_eff),bits(out.s),comp,prop,applied,total,after,gc,gc if applied>0 else 0,tv,phys['margin'],phys['refr'],phys['energy'],phys['down'],phys['supra'],phys['finite'],phys['post_latch'],bits(out.error),plateau,branch,bits(out.v_d),centered))
                return out
            stack.enter_context(local_method(tree,'step',tstep));stack.enter_context(local_method(pyr,'step',pstep))
        yield
