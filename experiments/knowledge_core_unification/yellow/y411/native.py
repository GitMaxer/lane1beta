"""Y387 disposable local comparator prediction and event-count-preserving current redistribution."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..y350.relation import world,key,drive,centered,fit,transform,compose,CONTEXT,PLACES
from ..y376.tokenizer import encode
from ..y379.route import StrictRoute
from ..y343.normalize import normalize
from ..y344.project import project
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.global_merge.native_memory_response import interact
from ziwago.organism.trainer_handoff import data_sha256
from ..y276.bank import canonical
from ..y295.native import QUERIES,pack
from ..y313.native import address
SEEDS=(25601,25603,25607)
ARMS=('factor',)

from ..y327.sparse import selected
from ..y286.bridge import qualified
from ..y250.readout import target
from ..y332.geometry import old_span
from ..y334.secant import step
from ..y360.monotone import update
from ..y395.local import propose
from ..y395.profile import conservative
from ..y410.latch import fit as latch_fit,decide as latch_decide
TRAIN=('Describe the recorded observation of {} in {}.','What does the instrument show for {} in {}?')
HELD=('Report the observed status for {} in {}.','What measurement was registered for {} in {}?')

def native(core,seed,torch,checkpoint=None):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    core.moe_cortex.capture_zone_afferents=True
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def arr(t):return t.detach().float().cpu().contiguous().numpy().copy()
    base=core.export_runtime_state();pin=digest();rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate());start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2]);assert digest()==pin
    body,names,anchors,subjects,_,_=world(seed);m=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    truth={k:{} for k in CONTEXT}
    for s in names:
        for ctx in CONTEXT if s in subjects else ('A',):
            k=key(s,ctx);proof,pins=qualified(m,k);assert (proof,pins)==qualified(large,k)
            truth[ctx][s]=dict(key=k,pins=list(pins),proof=proof,address=address(k).tolist())
    shifts=None;amplitudes=None
    def set_shift():
        for p,delta in zip([col.pyr for col in core.moe_cortex.columns],shifts,strict=True):
            theta=p.theta+float(delta);c=p.cfg
            if torch.any((theta<c.theta-c.theta_homeostasis_limit)|(theta>c.theta+c.theta_homeostasis_limit)):
                raise ValueError('threshold outside native bounds')
            p.theta.copy_(theta)
    def observed_tick(a,drive,full=False,tonic=None,target_counts=None):
        calls={};receipts={};originals=[]
        for cid,col in enumerate(core.moe_cortex.columns):
            pool=col.pyr;original=pool.step;had='step' in vars(pool);old=vars(pool).get('step')
            originals.append((pool,had,old))
            def observe(*args,_cid=cid,_pool=pool,_old=original,**kwargs):
                assert _cid not in calls
                before=arr(_pool.refr).reshape(-1);basal=arr(args[0] if args else kwargs["g_ampa"]).reshape(-1)
                # The stock native column supplies uniform nonnegative 1.5 current.
                assert len(args)>=4 and 'i_ext' not in kwargs
                orig=args[3];original=arr(orig).reshape(-1);assert np.all(original==1.5)
                current=original;rec=None
                if tonic is not None:
                    assert tonic in ('sham','active')
                    assert target_counts is not None
                    candidate,rec=propose(_pool,args,kwargs,zone=_cid,target=int(target_counts[_cid]),sham=tonic=='sham')
                    if candidate is not None:
                        current=candidate
                        args=(*args[:3],torch.as_tensor(current,device=orig.device,dtype=orig.dtype).reshape(orig.shape),*args[4:])
                out=_old(*args,**kwargs)
                if tonic is not None:
                    if rec is None:receipts[_cid]=dict(admitted=False,reason='local_capture_unavailable',target=int(target_counts[_cid]))
                    else:
                        actual=arr(out.v_s_pre_reset).reshape(-1)-arr(out.theta_eff).reshape(-1)
                        forecast=rec['gap']+rec['slope']*(current-1.5)
                        err=float(np.max(abs(actual-forecast)));count=int(arr(out.s).sum())
                        receipts[_cid]=dict(admitted=True,gap=pack(rec['gap']),slope=pack(rec['slope']),eligible=pack(rec['eligible'],'<i4'),baseline_spikes=pack(rec['baseline_spikes'],'<i4'),
                            max_margin_error=err,actual_count=count,**{k:v for k,v in rec.items() if k not in ('gap','slope','eligible','baseline_spikes')})
                calls[_cid]=(arr(out.v_s_pre_reset).reshape(-1),arr(out.theta_eff).reshape(-1),before,arr(out.s).reshape(-1),basal,arr(out.v_d).reshape(-1),arr(out.v_a).reshape(-1),current)
                return out
            pool.step=observe
        column_originals=[]
        if drive is not None:
            for cid,col in enumerate(core.moe_cortex.columns):
                old=col.step;had='step' in vars(col);saved=vars(col).get('step')
                column_originals.append((col,had,saved))
                def with_drive(*args,_cid=cid,_old=old,**kwargs):
                    assert 'role_vsa_basal_drive' not in kwargs
                    ff=args[0] if args else kwargs['x_ff']
                    shape=(ff.shape[0],128) if ff.ndim==2 else (1,128)
                    d=ff.new_zeros(shape);d[:,drive[_cid]]=float(amplitudes[_cid])
                    return _old(*args,role_vsa_basal_drive=d,**kwargs)
                col.step=with_drive
        try:
            o=core._single_tick_cortical_step(a,hippocampal_learning_override=False);f=o.zone_event_frames[-1]
        finally:
            for col,had,old in column_originals:
                if had:col.step=old
                else:del col.step
            for pool,had,old in originals:
                if had:pool.step=old
                else:del pool.step
        ids=list(map(int,f.active_zone_ids));assert set(calls)==set(ids)
        lanes={k:np.zeros((2,128),dtype='<f4') for k in ('voltage','threshold','refractory','spikes','basal','v_d','v_a','tonic')}
        for c,values in calls.items():
            for k,v in zip(lanes,values,strict=True):assert v.shape==(128,);lanes[k][c]=v
        np.testing.assert_array_equal(lanes['spikes'].reshape(-1),arr(f.spikes_by_zone).reshape(-1))
        raw=arr(f.mesh_activity).reshape(128);src=f.mesh_final_source.detach().cpu().numpy().reshape(128).copy();n=int(np.sum(src>=0))
        assert f.zone_afferents is not None
        aff=arr(f.zone_afferents).reshape(128)
        return dict(tick=int(f.tick_id),raw=pack(raw),afferent=pack(aff),sources=pack(src,'<i4'),current_events=n,active=ids,local_receipts=receipts,lanes={k:pack(v) for k,v in lanes.items() if full or k in ('spikes','basal')})
    def present(mode,arm,s,j,chosen):
        restore()
        if mode=='shifted':
            set_shift();assert digest()==shift_pin
        text=QUERIES[j].format(s);ids=list(map(int,core.encode_text(text)));cue=arr(core.compute_stimulus_vec64(ids)).reshape(64).astype(float);x=interact(cue,address(truth['A'][s]['key']),.75)
        np.testing.assert_allclose(np.linalg.norm(x),np.linalg.norm(cue),rtol=0.,atol=2e-6)
        a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device);drive=None if mode=='stock' or arm=='off' else [selected(truth['A'][chosen]['key'],i,j if arm=='sham' else None) for i in range(2)];rows=[observed_tick(a,drive,full=True) for _ in range(4)]
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start[0]+4,start[1]+4)
        hit=[i for i,r in enumerate(rows) if r['current_events']>0];first=hit[0] if hit else None
        return dict(source=s,address_source=chosen,pins=truth['A'][s]['pins'],address_pins=truth['A'][chosen]['pins'],query_index=j,cue=text,ids=ids,cue_input=pack(cue),input=pack(x),drive=drive,rows=rows,first=first)
    # First four disjoint anchor observations. Only actual comparator gap is used.
    from ..y295.native import unpack
    cal=[present('stock','address',s,0,s) for s in anchors];gaps=[[],[]];basals=[[],[]]
    for r in cal:
        if r['first'] is None:raise ValueError('missing current anchor event')
        q=r['rows'][r['first']];v=unpack(q['lanes']['voltage']);th=unpack(q['lanes']['threshold']);refr=unpack(q['lanes']['refractory'])
        for cid in q['active']:
            gaps[cid].extend((v[cid]-th[cid])[refr[cid]<=0].astype(float).tolist());basals[cid].extend(unpack(q['lanes']['basal'])[cid][refr[cid]<=0].astype(float).tolist())
    if not all(gaps):raise ValueError('no eligible anchor column')
    shifts=np.clip([np.quantile(a,.9,method='linear') for a in gaps],0.,8.).astype('<f4');amplitudes=np.minimum(1.,.1*np.array([np.median(a) for a in basals])).astype('<f4');assert np.all(amplitudes>0)
    restore();pools=[col.pyr for col in core.moe_cortex.columns];oldtheta=[p.theta.clone() for p in pools];set_shift();shift_pin=digest()
    for p,t in zip(pools,oldtheta,strict=True):p.theta.copy_(t)
    assert digest()==pin
    groups=dict(paired=subjects[:8],held=subjects[8:])
    manifest=json.loads(json.dumps(dict(seed=seed,owner=pin,shifted_owner=shift_pin,only_theta=True,clock=start,anchors=anchors,subjects=subjects,groups=groups,truth=truth,memory256=m.generation,memory512=large.generation,cal=cal,shifts=shifts.tolist(),amplitudes=amplitudes.tolist(),eligible_counts=list(map(len,gaps)),protocol='Y411-live-latch-v1'),sort_keys=True,allow_nan=False))
    result=dict(manifest=manifest,arms={})
    if checkpoint is not None and checkpoint.exists():
        saved=json.loads(checkpoint.read_text());assert saved['manifest']==manifest;result=saved
    def save():
        if checkpoint is not None:
            tmp=checkpoint.with_suffix('.tmp');tmp.write_text(json.dumps(result,separators=(',',':'),allow_nan=False));tmp.replace(checkpoint)
    def snap():
        return (core.export_runtime_state(),digest(),(torch.random.get_rng_state(),np.random.get_state(),random.getstate()),(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)))
    def restore_state(state):
        core.load_runtime_state(state[0],remove_missing_attributes=True,_transactional=False)
        rng0=state[2];torch.random.set_rng_state(rng0[0]);np.random.set_state(rng0[1]);random.setstate(rng0[2]);assert digest()==state[1]
    def gate(s,ctx):
        record=truth[ctx][s];k=tuple(record['key']);p,pins=qualified(m,k);assert p==record['proof'] and canonical(pins)==canonical(record['pins'])
        return k
    initial=snap()
    for arm in ARMS:
        if arm in result['arms']:continue
        restore();set_shift();assert digest()==shift_pin
        M=np.zeros((256,32),dtype='<f8');N=M.copy();history=[];labels=[];A={};pairs={'B':{},'C':{}};AG={};BG={k:{} for k in ('B','C','D','E')};T={};D={};Q=None;resolver=None
        def exposure(s,ctx,templ,training):
            nonlocal M,N
            text=templ.format(s,CONTEXT[ctx]);resolved=None
            if training:k=gate(s,ctx);route_source=s;route_ctx=ctx
            else:
                token_ids=encode(text);resolved=resolver.route(token_ids)
                if resolved is None:raise ValueError('fixed named held source/context refused before tick')
                k,p0,pins0=resolved;route_source=k[5];route_ctx=next(c0 for c0,p0 in PLACES.items() if tuple(k[:3])==p0)
                if route_source!=s or route_ctx!=ctx:raise ValueError('wrong named held source/context refused before tick')
            ids=list(map(int,core.encode_text(text)))
            if resolved is not None:assert ids==token_ids
            cue=arr(core.compute_stimulus_vec64(ids)).reshape(64).astype(float);x=interact(cue,address(k),.75)
            a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device);salt=(TRAIN+HELD).index(templ);route=[drive(seed,arm,route_source,route_ctx,i) for i in range(2)]
            start0=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));rows=[];first=None;write=None;pair=None;predictions={}
            for i in range(8):
                r=observed_tick(a,route);rows.append(r)
                if r['current_events'] and first is None:
                    first=i;basal=unpack(r['lanes']['basal']);u=centered(basal,seed,arm,ctx)
                    if training and ctx=='A' and u is not None:
                        y=target(factual(body,_probe(k)).paired);q=old_span(history,256);before=M;M,rec=step(M,u,y,q,2)
                        N,mon=update(N,u,y,history,labels)
                        write=dict(**rec,teacher=y.tolist(),after_sha256=pack(M,'<f8')['sha256'],monotone=dict(**mon,after_sha256=pack(N,'<f8')['sha256']))
                        history.append(u);labels.append(y);A[s]=y
                        if s in groups['paired']:AG.setdefault(s,[]).append(u)
                    elif training and ctx!='A':
                        assert s in groups['paired']
                        if u is not None:BG[ctx].setdefault(s,[]).append(u)
                        if ctx in ('B','C') and s in A:
                            y=target(factual(body,_probe(k)).paired);pairs[ctx][s]=(A[s],y);pair=y.tolist()
                    elif not training and u is not None:
                        pred=u@M
                        if ctx=='A':predictions['native']=pred.tolist();predictions['monotone']=(u@N).tolist()
                        else:
                            t0=T.get(ctx);d0=D.get(ctx)
                            predictions['raw']=None if t0 is None else transform(pred,t0).tolist()
                            if t0 is not None and d0 is not None:
                                def shifted(f,d):
                                    v=f+d;n=float(np.linalg.norm(v));return None if n<=1e-12 else v/n
                                for name,v in (('native',shifted(u,d0)),('unaligned',u),('wrong_inverse',shifted(centered(basal,seed,arm,ctx,True),d0))):
                                    if v is None:predictions[name]=None;continue
                                    q,rho=normalize(v,M,Q);predictions[name]=None if q is None else project(transform(q,t0)).tolist()
                                    if name=='native':
                                        predictions['no_T']=None if q is None else project(q).tolist()
                                        qn,rhon=normalize(v,N,Q);assert rhon==rho
                                        predictions['monotone']=None if qn is None else project(transform(qn,t0)).tolist()
                                        predictions['rho']=rho
                                        if ctx in ('D','E'):
                                            other=T.get('E' if ctx=='D' else 'D')
                                            predictions['wrong_order']=None if q is None or other is None else project(transform(q,other)).tolist()
                                            predictions['monotone_wrong_order']=None if qn is None or other is None else project(transform(qn,other)).tolist()
                                if ctx in ('D','E') and D.get('B') is not None and D.get('C') is not None:
                                    uc=shifted(u,D['B']+D['C'])
                                    qc,_=normalize(uc,M,Q) if uc is not None else (None,None)
                                    predictions['cold_chart']=None if qc is None else project(transform(qc,t0)).tolist()
            assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start0[0]+8,start0[1]+8)
            return dict(source=s,context=ctx,pins=truth[ctx][s]['pins'],proof=truth[ctx][s]['proof'],cue=text,ids=ids,cue_input=pack(cue),input=pack(x),drive=route,rows=rows,first=first,write=write,pair=pair,predictions=predictions,resolved=None if resolved is None else dict(key=list(resolved[0]),proof=resolved[1],pins=resolved[2]))
        trainA=[exposure(s,'A',t,True) for s in subjects for t in TRAIN];MA=pack(M,'<f8');NA=pack(N,'<f8');Q=old_span(history,256)
        other={ctx:[exposure(s,ctx,t,True) for s in groups['paired'] for t in TRAIN] for ctx in ('B','C','D','E')};assert MA==pack(M,'<f8') and NA==pack(N,'<f8')
        orders={ctx:[s for s in groups['paired'] if s in pairs[ctx]] for ctx in ('B','C')}
        for ctx in ('B','C'):
            order=orders[ctx];T[ctx]=fit([pairs[ctx][s][0] for s in order],[pairs[ctx][s][1] for s in order]) if order else None
        if T['B'] is not None and T['C'] is not None:T['D']=compose(T['B'],T['C']);T['E']=compose(T['C'],T['B'])
        for ctx in ('B','C','D','E'):
            if all(len(AG.get(s,()))==len(BG[ctx].get(s,()))==2 for s in groups['paired']):
                D[ctx]=np.stack([np.mean(AG[s],axis=0) for s in groups['paired']]).mean(axis=0)-np.stack([np.mean(BG[ctx][s],axis=0) for s in groups['paired']]).mean(axis=0)
        source={s:[] for s in subjects};context={k:[] for k in CONTEXT}
        for r in trainA:source[r['source']].append(r['ids']);context['A'].append(r['ids'])
        for ctx,rr in other.items():
            for r in rr:context[ctx].append(r['ids'])
        resolver=StrictRoute(m,source,context);before=digest();control=[]
        tests=[]
        for s in groups['held']:
            pair=next(v for v in groups['held'] if v!=s)
            tests.extend((('unknown_subject',f'Report the observed status for held-999 in north.'),
                ('unknown_context',f'Report the observed status for {s} in upstairs.'),
                ('missing_context',f'Report the observed status for {s}.'),
                ('two_subjects',f'Report the observed status for {s} and {pair} in north.'),
                ('unknown_plus_known',f'Report the observed status for held-999 and {s} in north.'),
                ('two_contexts',f'Report the observed status for {s} in north and in south.')))
        for kind,text in tests:
            ids=encode(text);v=resolver.route(ids)
            if v is not None:raise ValueError('invalid route '+kind)
            control.append(dict(kind=kind,text=text,ids=ids))
        assert digest()==before
        state=snap();held=[];probe_subjects=groups['held'][:4]
        def probe(s,ctx,mode,kind,reference=None,latch_plan=None,stale=False):
            text=(HELD[1] if kind in ('held','early','stale') else TRAIN[0]).format(s,CONTEXT[ctx]);token_ids=encode(text);resolved=resolver.route(token_ids)
            if resolved is None:raise ValueError('fixed named held source/context refused')
            k,p0,pins0=resolved
            if k!=key(s,ctx):raise ValueError('wrong held route')
            ids=list(map(int,core.encode_text(text)));assert ids==token_ids
            cue=arr(core.compute_stimulus_vec64(ids)).reshape(64).astype(float)
            wrong=probe_subjects[(probe_subjects.index(s)+1)%len(probe_subjects)]
            routed=None;route=None;tonic=None
            if mode=='stock':x=cue
            elif mode in ('zero','cal_zero'):
                x=np.zeros_like(cue);tonic='active' if mode=='cal_zero' else None
            elif mode in ('keyed','shuffled','cal_keyed','cal_sham','cal_wrong'):
                routed=wrong if mode in ('shuffled','cal_wrong') else s;dk=gate(routed,ctx)
                tonic='sham' if mode=='cal_sham' else 'active' if mode in ('cal_keyed','cal_wrong') else None
                x=interact(cue,address(dk),.75)
                np.testing.assert_allclose(np.linalg.norm(x),np.linalg.norm(cue),rtol=0.,atol=2e-6)
                route=[drive(seed,arm,routed,ctx,i) for i in range(2)]
            else:raise ValueError('mode')
            a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
            start0=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));rows=[]
            stop=None;last_decision=None
            for tick_i in range(8):
                targets=None if reference is None else reference[tick_i]
                rows.append(observed_tick(a,route,full=True,tonic=tonic,target_counts=targets))
                if latch_plan is not None:
                    available=rows[:-1] if stale else rows
                    if available:
                        last_decision=latch_decide(available,latch_plan)
                        # Candidate is computed from actual observed frames only.
                        # Separate literal-route and actual delivered drive witness.
                        if last_decision['winner']==k[5] and routed==k[5] and route is not None:
                            stop=dict(actual_tick=tick_i+1,observed_tick=last_decision['tick'],candidate=last_decision['winner'],previous_active_tick=last_decision['previous_active_tick'],stale=stale)
                            break
            count=len(rows)
            assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start0[0]+count,start0[1]+count)
            first=next((i for i,r in enumerate(rows) if r['current_events']>0),None)
            return dict(source=s,context=ctx,snapshot='trained_calibrated',kind=kind,mode=mode,resolved=dict(key=list(k),proof=p0,pins=pins0),drive_source=routed,drive=route,
                        cue=text,ids=ids,cue_input=pack(cue),input=pack(x),rows=rows,first=first,
                        stop=stop,decision=last_decision,configured_mass=0. if route is None else float(sum(len(v)*float(amplitudes[i]) for i,v in enumerate(route))),
                        delivered_mass=0. if route is None else float(sum(sum(len(route[i])*float(amplitudes[i]) for i in r['active']) for r in rows)))
        uniform=('stock','keyed','shuffled','zero');candidate=('cal_keyed','cal_sham','cal_wrong','cal_zero')
        prototypes=[];basis={}
        for s in probe_subjects:
            for mode in uniform:
                restore_state(state);r=probe(s,'A',mode,'prototype');prototypes.append(r)
                if mode=='keyed':basis[s]=np.array([[int(unpack(z['lanes']['spikes'])[i].sum()) for i in range(2)] for z in r['rows']],dtype=int)
        budgets={s:conservative(np.stack([v for k,v in basis.items() if k!=s])).tolist() for s in probe_subjects}
        for s in probe_subjects:
            for mode in candidate:
                restore_state(state);prototypes.append(probe(s,'A',mode,'prototype',budgets[s]))
        for s in probe_subjects:
            for mode in uniform+candidate:
                restore_state(state);held.append(probe(s,'A',mode,'held',budgets[s] if mode.startswith('cal_') else None))
        plans={fam:latch_fit({s:next(r['rows'] for r in prototypes if r['source']==s and r['mode']==fam) for s in probe_subjects}) for fam in ('cal_keyed',)}
        early=[];stale_rows=[]
        for s in probe_subjects:
            for mode in candidate:
                restore_state(state);early.append(probe(s,'A',mode,'early',budgets[s],plans['cal_keyed']))
                restore_state(state);stale_rows.append(probe(s,'A',mode,'stale',budgets[s],plans['cal_keyed'],stale=True))
        restore_state(state);assert MA==pack(M,'<f8') and NA==pack(N,'<f8')
        result['arms'][arm]=dict(trainA=trainA,other=other,read=held,prototypes=prototypes,early=early,stale=stale_rows,budgets=budgets,operator=MA,monotone_operator=NA,route_controls=control,route_controls_state_neutral=True,
            transforms=T,charts={k:pack(v,'<f8') for k,v in D.items()},paired_sources=orders,owner=state[1],initial_owner=initial[1],probe_subjects=probe_subjects);save()
        print(seed,'Y411',len(held),'matched physical attempts',flush=True)
    restore();return dict(**result,physical_ticks=1296+sum(len(r['rows']) for arm in result['arms'].values() for field in ('early','stale') for r in arm[field]),calibration_ticks=16,rollback_exact=True,no_native_training=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);checkpoint=a.out.with_suffix('.partial.json')
    try:c=native(core,a.seed,torch,checkpoint)
    finally:core.close()
    out=dict(scope='Y411 live observed event latch; isolated physical early execution; no native synapse learning',assets=ASSETS,torch=torch.__version__,capture=c)
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(a.out)
    if checkpoint.exists():checkpoint.unlink()
if __name__=='__main__':main()
