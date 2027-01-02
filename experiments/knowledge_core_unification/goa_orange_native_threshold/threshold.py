"""Actual tiny Flat comparator/dose diagnostic, separate calibration and HELD.

No forced threshold, current, extra arm tick, decoder or native byte change.
The source-matched roles are issued by current G05 under explicit activation
identity and actual input h64; alternate source roles remain live controls.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from hashlib import sha256
import json, random
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import tempfile

import numpy as np
import torch

from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
from experiments.knowledge_core_unification.decoupled_hdc_zap.native import Trace,digest,scoped_native_readout
from experiments.knowledge_core_unification.decoupled_hdc_zap.native_audit import _check_trace
from experiments.knowledge_core_unification.goa_orange_native.role_bridge import prepare_native_read,open_native_read
from experiments.knowledge_core_unification.goa_orange_reading.reading import LocalReadingSession
from experiments.knowledge_core_unification.goa_orange_integration.native_selection import select_native_roles
from experiments.knowledge_core_unification.goa_orange_native_counterfactual import counterfactual as n2

SOURCE='fceeb620e3af4dd4660e9a85f2fa21547fc5f62f'
CAL_SEEDS=(13101,13103,13105,13107)
HELD_SEEDS=(13109,13111,13113,13117,13119,13121)
WARM_CANDIDATES=(0,32,64,96)
FRACTIONS=(.25,.5,.75,1.)
BASE_WARM=64
NEAR=(.001,.01,.1,1.)
MAX_GAIN=.2
ROBUST_MARGIN=1e-4


def _arg(a,kw,i,name):
    if i<len(a):return a[i]
    return kw.get(name)


@contextmanager
def observed_comparator(owner):
    """Capture actual inputs/outputs from the existing USNeuronPool.step.

    This is read-only and installed *after* eval rollback takes its snapshot.
    Refractory state before the call equals comparator-time refractory on the
    current implementation (decrement is after comparison/reset). The down
    latch can suppress/clamp already-computed somatic voltage; exclude it.
    """
    rows=[]
    with ExitStack() as stack:
        for z,col in enumerate(owner.moe_cortex.columns):
            pyr=col.pyr;old=pyr.step;had='step' in pyr.__dict__;previous=pyr.__dict__.get('step')
            def wrap(*a,_old=old,_p=pyr,_z=z,**kw):
                refr=n2._array(_p.refr)
                inputs={}
                for i,n in enumerate(('g_ampa','g_nmda','g_gaba','i_ext')):
                    v=_arg(a,kw,i,n)
                    inputs[n]=n2._array(v) if isinstance(v,torch.Tensor) else np.array(0. if v is None else v)
                out=_old(*a,**kw)
                spikes=n2._array(out.s)
                down=(n2._array(_p.down_phase_mask).astype(bool) if getattr(_p,'enable_elif_metabolic_gate',False)
                      and hasattr(_p,'down_phase_mask') else np.zeros(spikes.shape,dtype=bool))
                pre=n2._array(out.v_s_pre_reset);theta=n2._array(out.theta_eff)
                if pre.shape!=theta.shape or pre.shape!=spikes.shape or refr.shape!=spikes.shape or down.shape!=spikes.shape:
                    raise RuntimeError('comparator state changed shape; no causal interpretation')
                eligible=(refr<=0)&~down;finite=np.isfinite(pre)&np.isfinite(theta)&np.isfinite(refr)
                expected=(pre>theta)&eligible&finite
                valid=bool(np.all(finite) and np.array_equal(expected,spikes!=0))
                rows.append(dict(tick=int(owner.chemistry.tick),cortical_tick=int(owner.moe_cortex.global_clock_tick),zone=_z,
                    **inputs,vd=n2._array(out.v_d),va=n2._array(out.v_a),pre_reset=pre,
                    theta=theta,margin=pre.astype(np.float64)-theta.astype(np.float64),
                    refractory=refr,down=down,eligible=eligible,spikes=spikes,comparator_valid=valid))
                return out
            setattr(pyr,'step',wrap)
            stack.callback(setattr,pyr,'step',previous) if had else stack.callback(delattr,pyr,'step')
        yield rows


def free_read(owner,key):
    before=capture_native_checkpoint(owner);rng=n2._pin_rng();trace=Trace.empty();t=perf_counter_ns()
    with scoped_native_readout(owner,None,trace,enabled=False,disposable=True):
        with owner.evaluation_context(strict_content=True):
            with n2.observed_physics(owner) as (cols,frames), observed_comparator(owner) as pyr:
                q0=owner.compute_stimulus_vec64(list(key))
                q,poles,_=owner._prepare_language_query(n2._prompt(key),q0,fast=True,hippocampal_learning_override=False)
                q=owner._decoder_query(q,poles)
                ids,support,finish=owner._synthesize_single_beam_from_weights_only(q,torch.zeros_like(q),(0,0),max_tokens=3,use_ngrams=False)
                ticks=int(owner.chemistry.tick)-before.tick
                out=dict(input_sha=digest(q0),ca3_sha=digest(q),tokens=list(map(int,ids)),decoded=owner.decode_tokens(ids),
                         finish=finish,ticks=ticks,columns=cols,frames=frames,pyr=pyr,ca3_history=trace.ca3,
                         queries=trace.queries,physical=trace.physical)
    assert capture_native_checkpoint(owner)==before and n2._pin_rng()==rng
    _check_trace(trace)
    out.update(elapsed_ns=perf_counter_ns()-t,rollback=True)
    return out


def margin_summary(rows):
    vals=[];positive=[];spikes=0;cells=0;invalid=0;refractory=0;down=0
    for r in rows:
        cells+=r['margin'].size;refractory+=int((r['refractory']>0).sum());down+=int(r['down'].sum())
        if not r['comparator_valid']:
            invalid+=1;continue
        m=r['margin'][r['eligible']];vals.extend(abs(m).tolist());positive.extend((-m[m<=0]).tolist());spikes+=int(np.count_nonzero(r['spikes']))
    return dict(rows=len(rows),cells=cells,comparator_invalid_rows=invalid,eligible_cells=len(vals),refractory_cells=refractory,
                down_cells=down,spikes=spikes,min_abs_margin=min(vals) if vals else None,
                min_nonspike_gap=min(positive) if positive else None,
                median_abs_margin=float(np.median(vals)) if vals else None,
                near={str(k):sum(x<k for x in vals) for k in NEAR})


def choose_policy(rows):
    complete=[]
    for r in rows:
        m={x['warm_ticks']:x['stock_margin']['min_abs_margin'] for x in r.get('candidates',())
           if x['stock_margin']['comparator_invalid_rows']==0 and x['stock_margin']['min_abs_margin'] is not None}
        if set(m)==set(WARM_CANDIDATES):complete.append(m)
    scores={str(k):float(median(x[k] for x in complete)) for k in WARM_CANDIDATES} if complete else {}
    if len(complete)<2:
        return dict(warm_ticks=BASE_WARM,qualified=False,complete_calibration_owners=len(complete),scores=scores,
                    reason='fewer_than_two_complete_calibration_owners')
    best=min(WARM_CANDIDATES,key=lambda k:(scores[str(k)],k!=BASE_WARM,k))
    return dict(warm_ticks=best,qualified=True,complete_calibration_owners=len(complete),scores=scores,
                reason='minimum_median_eligible_stock_comparator_gap')


def warm_increment(core,bank,previous,target):
    if type(previous) is not int or type(target) is not int or previous%4 or target%4 or target<previous:raise ValueError('warm budget')
    start=int(core.chemistry.tick);weight=fixture.weight_sha(core);pin=bank.fingerprint();spikes=0;ticks=0;tags=0
    for i in range(previous//4,target//4):
        cue=core.compute_stimulus_vec64(list(n2.SOURCES[i%len(n2.SOURCES)]))
        out=core.life.present(core,cue,plastic_override=False,hippocampal_learning_override=False,dwell_min_ticks=4)
        frames=tuple(out.zone_event_frames);ticks+=len(frames)
        spikes+=sum(int(torch.count_nonzero(f.spikes_by_zone)) for f in frames)
        tags+=sum(int((f.mesh_final_source>=0).sum()) for f in frames if f.mesh_final_source is not None)
    same=fixture.weight_sha(core)==weight
    assert int(core.chemistry.tick)-start==ticks and bank.fingerprint()==pin
    return dict(previous=previous,requested=target,ticks=ticks,spikes=spikes,tags=tags,tracked_weights_unchanged=same,
                admitted=same and ticks==target-previous,bank_unchanged=True)


def setup(seed,root):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=fixture.owner(seed,root)
    try:
        core.ba44_syntax_enabled=True;core.ba44_syntax_gain=float(core.ba44_syntax_bridge.SNN_SYNTAX_GAIN)
        core.life.cfg.ticks_per_token=4;core.life.cfg.language_full_window=True
        bank=NativeKnowledgeCore(2,Layout(),capacity=len(n2.SOURCES));view=CoordinateView(core,bank)
        lessons=n2.acquire_sources(core,bank);pair=n2.qualified_pair(bank)
        return core,bank,NKB2GeometryPort(core,bank,view),lessons,pair
    except BaseException:
        core.close();raise


def role_selection(adapter,page,other,key):
    owner=adapter.owner;b=adapter.bank;pin=b.fingerprint();native_before=capture_native_checkpoint(owner)
    h=n2.source_code(owner,b.layout,key)
    assert h.fingerprint==page.code.fingerprint
    chem=owner.chemistry
    energy=np.clip(n2._array(chem.zone_atp*(1-chem.zone_ado)),0.,1.)
    recurrent=[]
    for z in range(b.zones):
        v=getattr(owner.moe_cortex,'_last_col_spikes',{}).get(z)
        recurrent.append(float((v!=0).float().mean()) if v is not None and v.numel() else 0.)
    c=tuple(float(np.clip(getattr(chem.s,k,0.)/2.,0.,1.)) for k in ('ach','ne','da','ht'))
    act=b.plan(h,energy,recurrent,c,b.zones,adaptive=False)
    reader=LocalReadingSession(b);rr=tuple(reader.read(h,act,active=(i,),threshold=.2,limit=2) for i in range(3))
    selection=select_native_roles(adapter,reader,rr,min_gap=.05,activation=act)
    info=dict(status=selection.status,sources=selection.sources,margins=selection.margins,
              qualification_calls=selection.qualification_calls,activation_pin=rr[0].activation_pin,
              counts=[asdict(r.counts) for r in rr])
    assert b.fingerprint()==pin and capture_native_checkpoint(owner)==native_before
    if selection.prepared is None:return None,info
    if tuple(x.key for x in selection.prepared.role_pins)!=(page.key,)*3:
        info['status']='source_identity_mismatch';return None,info
    wrong=prepare_native_read(adapter,tuple(adapter.view.address(other.key,r) for r in ROLES),atlas_digest=sha256(b'n3-live-wrong-source').hexdigest())
    assert b.fingerprint()==pin and capture_native_checkpoint(owner)==native_before
    return (selection.prepared,wrong),info


def bridge_read(adapter,read,key,*,observe=False,targets=None):
    with open_native_read(adapter,read,mode='observe' if observe else 'C',budget=2,max_gain=MAX_GAIN) as receipts:
        with n2.capture_doses(adapter.owner,targets) as doses:out=free_read(adapter.owner,key)
    assert len(receipts)==1
    r=receipts[0]
    expected=[(*d['key'],d['record'],d['geometry'],d['applied']) for d in doses]
    actual=[(w.position,e.tick,e.role.zone,e.role.role,e.role.key,e.role.lane_sha,e.dose) for w in r.windows for e in w.exposures]
    assert actual==expected
    out.update(receipt=json.loads(r.wire()),doses=doses,effective_joins=r.count_effective_joins,operator_calls=r.operator_calls)
    return out


def target_caps(a,b,fraction):
    if fraction not in FRACTIONS:raise ValueError('predeclared physiological fraction')
    aa=n2._dose_map(a);bb=n2._dose_map(b)
    if any(not np.isfinite(x['cap']) or x['cap']<0 for x in [*a,*b]):raise ValueError('invalid native cap')
    return {k:fraction*min(aa[k]['cap'],bb[k]['cap']) for k in sorted(aa.keys()&bb.keys()) if min(aa[k]['cap'],bb[k]['cap'])>0}


def compare_margin(a,b):
    ar={(r['tick'],r['zone']):r for r in a};br={(r['tick'],r['zone']):r for r in b}
    if len(ar)!=len(a) or len(br)!=len(b):raise ValueError('duplicate actual comparator clock')
    common=sorted(ar.keys()&br.keys());cells=eligible=bad=flips=eligible_flips=sign_flips=explained=robust=0;ss=0.;maximum=0.;gaps=[];ratios=[];first=None;first_explained=None;first_robust=None;near={str(k):0 for k in NEAR}
    for key in common:
        x,y=ar[key],br[key]
        if x['margin'].shape!=y['margin'].shape:raise RuntimeError('paired comparator shape mismatch')
        cells+=x['margin'].size
        if not x['comparator_valid'] or not y['comparator_valid']:
            bad+=1;continue
        mask=x['eligible']&y['eligible'];eligible+=int(mask.sum())
        dx=y['margin']-x['margin'];absolute=abs(dx[mask]);gap=abs(x['margin'][mask]);spike_diff=(x['spikes']!=y['spikes']);sign_diff=(x['margin']>0)!=(y['margin']>0)
        exp=spike_diff&sign_diff&mask;rob=exp&(abs(x['margin'])>=ROBUST_MARGIN)&(abs(y['margin'])>=ROBUST_MARGIN)
        flips+=int(spike_diff.sum());eligible_flips+=int((spike_diff&mask).sum());sign_flips+=int((sign_diff&mask).sum());explained+=int(exp.sum());robust+=int(rob.sum())
        if first_explained is None and np.any(exp):first_explained=key
        if first_robust is None and np.any(rob):first_robust=key
        for k in NEAR:near[str(k)]+=int((gap<k).sum())
        if len(absolute):
            ss+=float(np.sum(absolute*absolute));maximum=max(maximum,float(absolute.max()));gaps.extend(gap.tolist())
            ratios.extend((absolute/np.maximum(gap,1e-12)).tolist())
        if first is None and np.any(spike_diff):first=key
    return dict(common_rows=len(common),same_keys=ar.keys()==br.keys(),cells=cells,eligible_cells=eligible,
                invalid_rows=bad,eligible_margin_rms=(ss/eligible)**.5 if eligible else None,eligible_margin_max=maximum,
                min_abs_margin=min(gaps) if gaps else None,max_delta_over_gap=max(ratios) if ratios else None,
                near=near,spike_flips_all=flips,spike_flips_common_eligible=eligible_flips,
                sign_crossings_common_eligible=sign_flips,explained_common_eligible_crossings=explained,
                robust_margin_crossings=robust,robust_margin_floor=ROBUST_MARGIN,
                first_spike_change=first,first_explained_crossing=first_explained,first_robust_crossing=first_robust)


def compare(a,b):
    out=n2.physical_compare(a,b)
    out['pyr']=n2._physical_delta(a['pyr'],b['pyr'],('g_ampa','g_nmda','g_gaba','i_ext','vd','va','pre_reset','theta','margin','spikes','eligible'),('tick','zone'))
    out['threshold']=compare_margin(a['pyr'],b['pyr'])
    if 'doses' in a and 'doses' in b:
        out['geometry_change']=n2.first_changed_geometry(a['doses'],b['doses'])
    return out


def stock_identical(a,b):
    r=compare(a,b)
    return all(r[k] for k in ('same_input','same_ca3','same_ca3_history','same_outcome','same_ticks','same_presented_inputs','same_active_zones')) and all(
        r[k]['same_keys'] and not any(x['changed'] for x in r[k]['fields'].values()) for k in ('columns','frames','pyr'))


def publish_arm(row):
    r=dict(row);r['margin_summary']=margin_summary(r['pyr']);r['columns']=n2._public_rows(r['columns']);r['frames']=n2._public_rows(r['frames'])
    # Preserve the measured comparator's full numerical operands and mask,
    # with hashes/shape/norm for other conductance and physiology tensors.
    raw=r['pyr'];r['pyr']=n2._public_rows(raw)
    for x,p in zip(r['pyr'],raw,strict=True):
        for k in ('pre_reset','theta','margin','eligible','refractory','down','spikes'):
            x[k]['values']=p[k].tolist()
    return r


def run_cal_owner(seed,root):
    core,b,adapter,lessons,pair=setup(seed,root)
    try:
        ticks=sum(x['ticks'] for x in lessons)
        if pair is None:return dict(seed=seed,status='no_same_zone_source_pair',lessons=lessons,physical_ticks=ticks)
        key=n2.SOURCES[int(pair[0].key[-1])];rows=[];warm=[];prev=0
        for target in WARM_CANDIDATES:
            w=warm_increment(core,b,prev,target);ticks+=w['ticks'];warm.append(w)
            if not w['admitted']:break
            prev=target;read=free_read(core,key);ticks+=read['ticks']
            rows.append(dict(warm_ticks=target,stock_margin=margin_summary(read['pyr']),stock_response=read['tokens'],finish=read['finish'],
                             input_sha=read['input_sha'],ca3_sha=read['ca3_sha'],ticks=read['ticks'],
                             parent=capture_native_checkpoint(core).state['runtime_sha256']))
        return dict(seed=seed,status='complete' if len(rows)==len(WARM_CANDIDATES) else 'warm_refused',lessons=lessons,
                    pair=[x.key for x in pair],candidates=rows,warm=warm,physical_ticks=ticks)
    finally:core.close()


def held_panel(core,b,adapter,pair,key,old_key,warm_ticks):
    before=capture_native_checkpoint(core);weight=fixture.weight_sha(core);pin=b.fingerprint();rng=n2._pin_rng()
    prepared,selection=role_selection(adapter,*pair,key)
    if prepared is None:return dict(warm_ticks=warm_ticks,status='g05_refused',qualification=selection,physical_ticks=0)
    old0=free_read(core,old_key);stock=free_read(core,key);observe=bridge_read(adapter,prepared[0],key,observe=True)
    if not stock_identical(stock,observe):raise RuntimeError('observation changed stock comparator')
    natural=[bridge_read(adapter,r,key) for r in prepared]
    arms={'old_before':old0,'stock':stock,'observe':observe,'natural_source':natural[0],'natural_wrong':natural[1]}
    records=[]
    for fraction in FRACTIONS:
        targets=target_caps(natural[0]['doses'],natural[1]['doses'],fraction)
        if not targets:
            records.append(dict(fraction=fraction,status='no_common_positive_cap'));continue
        label=f'{fraction:.2f}';a=bridge_read(adapter,prepared[0],key,targets=targets);c=bridge_read(adapter,prepared[1],key,targets=targets)
        arms[f'source_{label}']=a;arms[f'wrong_{label}']=c
        stats=compare(a,c);stats['dose_parity']=n2.dose_parity(a['doses'],c['doses'],targets)
        stats['same_effective_input']=all(stats[k] for k in ('same_input','same_ca3','same_ca3_history','same_ticks','same_presented_inputs'))
        records.append(dict(fraction=fraction,status='matched' if stats['dose_parity']['complete'] and stats['same_effective_input'] and not stats['threshold']['invalid_rows'] else 'unmatched',
                            targets=[dict(slot=k,dose=v) for k,v in targets.items()],compare=stats,
                            versus_stock=compare(stock,a)))
    old1=free_read(core,old_key);arms['old_after']=old1
    positive=old0['tokens']==list(old_key) and old0['finish']=='learned_eos'
    old_parity=stock_identical(old0,old1)
    assert old_parity and capture_native_checkpoint(core)==before and n2._pin_rng()==rng and b.fingerprint()==pin and fixture.weight_sha(core)==weight
    return dict(warm_ticks=warm_ticks,status='complete',qualification=selection,source_pair=[x.key for x in pair],
                parent=before.state['runtime_sha256'],weight_sha=weight,bank_sha=pin,
                bank_gain=b.gain(pair[0].zone),source_prompt=n2._prompt(key),old_prompt=n2._prompt(old_key),
                old_positive=positive,old_stock_parity=old_parity,old_positive_retained=positive and old_parity,
                stock_observe_exact=True,stock_margin=margin_summary(stock['pyr']),
                natural_compare=compare(natural[0],natural[1]),records=records,
                arms={k:publish_arm(v) for k,v in arms.items()},physical_ticks=sum(v['ticks'] for v in arms.values()))


def run_held_owner(seed,root,policy):
    core,b,adapter,lessons,pair=setup(seed,root)
    try:
        ticks=sum(x['ticks'] for x in lessons)
        if pair is None:return dict(seed=seed,status='no_same_zone_source_pair',lessons=lessons,physical_ticks=ticks)
        key=n2.SOURCES[int(pair[0].key[-1])];old_key=n2.SOURCES[int(pair[1].key[-1])];rows=[];warm=[];prev=0
        for target in sorted({BASE_WARM,policy['warm_ticks']}):
            w=warm_increment(core,b,prev,target);ticks+=w['ticks'];warm.append(w)
            if not w['admitted']:break
            prev=target;r=held_panel(core,b,adapter,pair,key,old_key,target);ticks+=r['physical_ticks'];rows.append(r)
        return dict(seed=seed,status='complete' if any(r['status']=='complete' for r in rows) else 'no_held_panel',lessons=lessons,
                    pair=[x.key for x in pair],warm=warm,panels=rows,physical_ticks=ticks)
    finally:core.close()


def _fixture_root(td):
    root=Path(td);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n')
    return root


def run_cal():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        root=_fixture_root(td);rows=[run_cal_owner(s,root) for s in CAL_SEEDS]
    return dict(stage='calibration',source=SOURCE,seeds=list(CAL_SEEDS),rows=rows,policy=choose_policy(rows),physical_ticks=sum(x['physical_ticks'] for x in rows))


def run_held(cal):
    if cal.get('stage')!='calibration' or cal.get('source')!=SOURCE or cal.get('seeds')!=list(CAL_SEEDS) or cal['policy']!=choose_policy(cal['rows']):
        raise ValueError('current frozen calibration receipt required')
    policy=cal['policy'];torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        root=_fixture_root(td);rows=[run_held_owner(s,root,policy) for s in HELD_SEEDS]
    return dict(stage='held',source=SOURCE,seeds=list(HELD_SEEDS),policy=policy,calibration_pin=sha256(json.dumps(cal,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
                rows=rows,physical_ticks=sum(x['physical_ticks'] for x in rows))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('calibrate','held'),required=True);p.add_argument('--calibration',type=Path);a=p.parse_args()
    if a.stage=='calibrate':out=run_cal()
    else:
        if a.calibration is None:p.error('--calibration is required for held')
        out=run_held(json.loads(a.calibration.read_text()))
    print(json.dumps(out,allow_nan=False))
