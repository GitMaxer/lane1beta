"""Actual native C/ZAP operator transport. Independent source-memory readout,
no token oracle and no production runtime edits. Post-CA3 injection occurs
at the existing temporal vector boundary of _language_token_components only:
CA3 pole selection, preparatory/motor ticks and query remain untouched.
"""
from __future__ import annotations
import argparse, contextlib, json, random, time, inspect, subprocess
from collections import Counter
from pathlib import Path
from functools import wraps
from hashlib import sha256
import numpy as np
import torch
from ..blue_zone_activation import native as base
from ..blue_zone_activation.chem_gate import ChemReader
from ..blue_zone_activation.geometry import Geometry, unit as unit_rows, Frame, Reader
from ..blue_distributed_tangent.gram_sham import interact, unit
from ..blue_wave17_hypergraph.native_candidate import req, data_sha256, hasharray, GenerationCase, run_native_generation_probe, TokenizedDialogPair
from ..blue_wave17_native_policy.native_profiles import PROFILES

GAIN=.22
WIDTH=512
K=3
PILOT_ARMS=('stock','pre','post','post_sham')
ANSWERS=('gold circle','silver square','stone triangle')

def f64(t):
    return t.detach().float().cpu().contiguous().numpy().reshape(64).astype(float)

def combine(x,z,gain=GAIN):
    # A degenerate candidate is recorded as unavailable, not invented.
    if np.linalg.norm(z)<=1e-12 or np.linalg.norm(x)<=1e-12:return x.copy(),False
    d=unit(z)-float(unit(z)@unit(x))*unit(x)
    if np.linalg.norm(d)<=1e-12:return x.copy(),False
    return interact(x,unit(z),gain),True

class PilotProvider:
    # Provider API returns complete resonance matrix; full vector enters
    # matched physical cue without target, argmax, or token ids.
    def __init__(self,reader):
        self.reader=reader
        self.nbytes=reader.nbytes
        self.training=False
    def read(self,frame,atp,ado,pos):
        r,i,g=self.reader.read(frame,K,energy=atp,ado=ado)
        return r,dict(pages=i.tolist(),g=g.tolist(),plan='factorized',operator_bytes=self.nbytes)
    def finish(self,scores,eventful):
        pass
    def observe(self,target,native_result=None):
        pass
    def start_query(self):
        pass
    def begin_eval(self):
        self.training=False
    def report(self):
        return {}

@contextlib.contextmanager
def scoped(core,provider,frames,basis,arm,log,timing,sham):
    C=type(core);R=type(core.dendritic_plateau_readout);S=type(core.spiking_language_loop)
    prepare0=C._prepare_language_query;clean0=R.clean_up_stimulus_in_ca3_attractor
    components0=C._language_token_components;transmit0=C._transmit_temporal_vector
    tick0=C._single_tick_cortical_step; window0=C._present_language_window
    learn0=S.learn
    context={'prompt':None,'frame':None,'preparing':False,'component':False,'pos':None,'n':0}
    def record_read(x,frame,pos):
        atp=float(core.chemistry.zone_atp.mean());ado=float(core.chemistry.zone_ado.mean())
        start=time.perf_counter_ns();pin=frame.digest
        if arm=='stock':
            res=np.zeros((8,3));meta={'plan':'stock','pages':[],'g':[]}
        else:res,meta=provider.read(frame,atp,ado,pos)
        dt=time.perf_counter_ns()-start
        req(pin==frame.digest,'query mutated')
        z=res.ravel()@basis
        if arm=='post_sham':z=sham@z
        y,admitted=combine(x,z)
        timing['reader_ns'].append(dt)
        row=dict(prompt=context['prompt'],pos=pos,frame=pin,raw=hasharray(x),presented=hasharray(y),
                 admitted=admitted,atp=atp,ado=ado,raw_norm=float(np.linalg.norm(x)),
                 presented_norm=float(np.linalg.norm(y)),cos=float(unit(x)@unit(y)) if np.linalg.norm(x)>0 else None,
                 resonance=res.tolist(),reader_ns=dt,**meta)
        log.append(row)
        return y,row
    @wraps(prepare0)
    def prepare(self,prompt,*args,**kw):
        if self is not core:return prepare0(self,prompt,*args,**kw)
        p=prompt.strip();context.update(prompt=p,frame=frames.get(p),preparing=True)
        if context['frame'] is not None and hasattr(provider,'start_query'):provider.start_query()
        try:
            q,poles,first=prepare0(self,prompt,*args,**kw)
            if context['frame'] is not None:
                log.append(dict(kind='ca3_prepared',prompt=p,poles=[hasharray(f64(t)) for t in poles],query=hasharray(f64(q)),
                    pole_indices=list(self.last_selected_ca3_pole_indices),tick=int(self.chemistry.tick)))
            return q,poles,first
        finally:context['preparing']=False
    @wraps(clean0)
    def clean(self,q,*args,**kw):
        if self is not core.dendritic_plateau_readout or not context['preparing'] or context['frame'] is None:
            return clean0(self,q,*args,**kw)
        x=f64(q)
        if arm=='pre':
            y,row=record_read(x,context['frame'],-1)
            row['kind']='pre_read';present=torch.as_tensor(y,dtype=q.dtype,device=q.device)
        else:
            row=dict(kind='ca3_observation',prompt=context['prompt'],raw=hasharray(x),presented=hasharray(x));log.append(row)
            present=q
        out=clean0(self,present,*args,**kw);row['cleaned']=hasharray(f64(out[0]))
        return out
    @wraps(components0)
    def components(self,q,prefix,pos,*args,**kw):
        if self is not core or context['frame'] is None:return components0(self,q,prefix,pos,*args,**kw)
        req(not context['component'],'nested token component')
        context.update(component=True,pos=int(pos),n=0)
        start=int(core.chemistry.tick)
        try:
            result=components0(self,q,prefix,pos,*args,**kw)
            if arm!='pre':req(context['n']==1,'post route must see exactly one temporal input')
            scores=result[0].get('mesh_decoder',result[0].get('spiking'))
            eventful=bool(core.spiking_language_loop.last_spike_nonzero)
            if scores is not None:
                provider.finish(scores,eventful)
            log.append(dict(kind='token_result',prompt=context['prompt'],pos=int(pos),tick_before=start,
                 tick_after=int(core.chemistry.tick),eventful=eventful,vocab=int(scores.numel()) if scores is not None else None,
                 winner=int(scores.argmax()) if scores is not None and scores.numel() else None,
                 score_hash=hasharray(scores.detach().float().cpu().contiguous().numpy()) if scores is not None else None))
            return result
        finally:context.update(component=False,pos=None)
    @wraps(transmit0)
    def transmit(self,vector):
        if self is not core or not context['component'] or context['frame'] is None or arm=='pre':
            return transmit0(self,vector)
        x=f64(vector);y,row=record_read(x,context['frame'],context['pos']);row['kind']='post_read'
        context['n']+=1
        # Exact stock bypass, never round-trip conversion.
        original=vector if not row['admitted'] else torch.as_tensor(y,dtype=vector.dtype,device=vector.device)
        out=transmit0(self,original)
        row['physical_transport']=hasharray(f64(out))
        return out
    @wraps(tick0)
    def tick(self,*args,**kw):
        if self is not core:return tick0(self,*args,**kw)
        start=int(core.chemistry.tick);ts=time.perf_counter_ns()
        out=tick0(self,*args,**kw)
        timing['physical_ns'].append(time.perf_counter_ns()-ts)
        timing['physical_ticks'].append(int(core.chemistry.tick)-start)
        if context['preparing'] and context['frame'] is not None and args and isinstance(args[0],torch.Tensor):
            log.append(dict(kind='prep_tick',prompt=context['prompt'],input=hasharray(f64(args[0])),
                start=start,end=int(core.chemistry.tick)))
        return out
    @wraps(window0)
    def window(self,x,*args,**kw):
        if self is not core:return window0(self,x,*args,**kw)
        start=int(core.chemistry.tick);ts=time.perf_counter_ns()
        out=window0(self,x,*args,**kw)
        timing['physical_ns'].append(time.perf_counter_ns()-ts)
        timing['physical_ticks'].append(int(core.chemistry.tick)-start)
        # Router frames are actual physical receipts, not an external label.
        if context['frame'] is not None:
            fs=tuple(getattr(out,'zone_event_frames',()))
            log.append(dict(kind='physical_window',prompt=context['prompt'],pos=context['pos'],
                 input=hasharray(f64(x)),start=start,end=int(core.chemistry.tick),frames=[
                   dict(tick=int(f.tick_id),router=hasharray(f64(f.router_input))) for f in fs
                   if isinstance(getattr(f,'router_input',None),torch.Tensor)
                   and f.router_input.numel()==64]))
        return out
    @wraps(learn0)
    def learn(self,cortical_out,target_token,*args,**kw):
        result=learn0(self,cortical_out,target_token,*args,**kw)
        if self is core.spiking_language_loop:provider.observe(int(target_token),result)
        return result
    changes=((C,'_prepare_language_query',prepare,prepare0),(R,'clean_up_stimulus_in_ca3_attractor',clean,clean0),
             (C,'_language_token_components',components,components0),(C,'_transmit_temporal_vector',transmit,transmit0),
             (C,'_single_tick_cortical_step',tick,tick0),(C,'_present_language_window',window,window0),
             (S,'learn',learn,learn0))
    for cls,n,nw,old in changes:setattr(cls,n,nw)
    try:yield
    finally:
        for cls,n,nw,old in changes:setattr(cls,n,old)

def corpus_plan(core,seed,compact=False):
    rows,prov=base.corpus(core,seed,'conditional')
    words=tuple(np.random.default_rng(seed+781).permutation(ANSWERS))
    n=3 if compact else 6;m=2 if compact else 4
    def selection(stage,split,count):
        return [r for y in range(3) for r in sorted([r for r in rows if r['stage']==stage and r['split']==split and r['y']==y],key=lambda r:r['key'])[:count]]
    a_train=selection('A','fit',n);b_train=selection('B','fit',m)
    a_held=selection('A','held',n);b_held=selection('B','held',m)
    def cases(rs,stage,family):
        return [GenerationCase(stage+'-'+family+'-'+str(r['key']),family,base.prompt(r,1),(words[r['y']],)) for r in rs]
    casesA=cases(a_train,'A','fit_rephrase')+cases(a_held,'A','novel_combo')
    casesB=cases(b_train,'B','fit_rephrase_B')+cases(b_held,'B','novel_combo_B')
    req(len(a_train)==3*n and len(b_train)==3*m and len(a_held)==3*n,'balanced cardinality')
    return rows,prov,words,a_train,b_train,a_held,b_held,casesA,casesB

def weights_subset(w):
    return {k:v for k,v in w.items() if isinstance(v,(int,float)) and ('delta_norm' in k or 'spiking_updates' in k)}

def matched_plan_shuffle(reads):
    # Derange observed plan assignments, not ground-truth labels. Histogram
    # is exactly preserved; if a majority exists not all assignments can change.
    original={}
    for r in reads:
        if r.get('kind')=='post_read' and r.get('pos')==0:
            f,p=r['frame'],r['plan']
            req(f not in original or original[f]==p,'ambiguous frame plan on held panel')
            original[f]=p
    if len(set(original.values()))<2:return original,{},0
    frames=sorted(original,key=lambda k:(original[k],k));plans=[original[k]for k in frames]
    shift=max(Counter(plans).values());new=dict(zip(frames,plans[shift:]+plans[:shift]))
    req(Counter(new.values())==Counter(original.values()),'histogram sham changed plan budget')
    changed=sum(new[k]!=original[k]for k in frames)
    req(changed==min(len(frames),2*(len(frames)-shift)),'suboptimal plan derangement')
    return original,new,changed

def summary_evaluation(post,core,cases):
    # Unrestricted actual selected tokens; expected tokens only in evaluator.
    by_case={c.case_id:core.encode_text(c.accepted[0]) for c in cases}
    raw=post.get('rows',post.get('cases',[]))
    result=Counter();groups={}
    if not isinstance(raw,list):return {}
    for r in raw:
        y=by_case[r['case_id']];ids=r.get('surface_ids',[])
        obs=dict(n=1,first=int(bool(ids) and ids[0]==y[0]),continuation=int(len(ids)>=2 and ids[:2]==y[:2]),
            complete=int(bool(r['completed_correct'])),learned_eos=int(bool(r['learned_eos'])),
            immediate_eos=int(bool(r['immediate_eos'])),eventless=int(r['eventless_decisions']))
        result.update(obs);groups.setdefault(r['family_id'],Counter()).update(obs)
    return dict(total=dict(result),by_family={k:dict(v) for k,v in groups.items()})

def run(seed,assets,out,arms=PILOT_ARMS,compact=True,provider_factory=None,a_waves=2,causal=False,experiment_metadata=None,histogram_sham=False,basis_by_arm=None,expected_projector_pin=None):
    core=base.make_core(seed,assets);geo=Geometry(seed+12150)
    rows,prov,words,a_train,b_train,a_held,b_held,casesA,casesB=corpus_plan(core,seed,compact)
    basis=np.linalg.qr(np.random.default_rng(seed+392).normal(size=(64,24)))[0].T
    sham=np.linalg.qr(np.random.default_rng(seed+283).normal(size=(64,64)))[0]
    if basis_by_arm is not None:
        req(set(basis_by_arm)==set(arms),'explicit matched transport basis inventory')
        basis_by_arm={k:np.asarray(v,float) for k,v in basis_by_arm.items()}
        req(all(L.shape==(24,64) and np.isfinite(L).all() and np.max(abs(L@L.T-np.eye(24)))<1e-10 for L in basis_by_arm.values()),'transport lift isometry')
    cfg,shape,modules=PROFILES['fullwindow_bank']
    fr={tuple(r['key']):geo.frame(r['roles'],'factorized') for r in rows}
    frames={base.prompt(r,f):fr[tuple(r['key'])] for r in rows for f in (0,1)}
    import ziwago.organism.integrated as integ
    def git_blob(p):
        b=Path(p).read_bytes();from hashlib import sha1
        return sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
    d=dict(seed=seed,status='preflight',source=prov,words=words,arms={},width=WIDTH,k=K,shape=shape,
           full_vocab=50257,scope='source_memory_post_ca3_actual_native',compact=compact,a_waves=a_waves,causal=causal,histogram_sham=histogram_sham,experiment_metadata=experiment_metadata,
           explicit_transport_bases={k:v.tolist()for k,v in basis_by_arm.items()} if basis_by_arm is not None else None,
           runtime_blobs={'flat':git_blob(inspect.getfile(type(core))),'integrated':git_blob(integ.__file__)},
           runtime_versions={'torch':torch.__version__,'cuda_available':torch.cuda.is_available()},
           source_pins={x.name:sha256(x.read_bytes()).hexdigest() for x in Path(__file__).parent.glob('*.py') if x.name in ('native_operator.py','native_operator_bank.py','native_operator_latency.py','native_operator_latency_run.py','engine.py','prepared.py','tensor_sketch.py','phasors.py','selector.py')})
    def save():
        t=out.with_suffix('.tmp');t.write_text(json.dumps(d,allow_nan=False));t.replace(out)
    save()
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)))
        req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete native vocabulary')
        core.configure_online_learning(enabled=False)
        d['initial_projector_pin']=hasharray(core.spiking_language_loop.w_projector.detach().float().cpu().numpy())
        if expected_projector_pin is not None:req(d['initial_projector_pin']==expected_projector_pin,'calibrated fixed W initialization mismatch')
        for r in a_train+b_train+a_held+b_held:
            for form in (0,1):
                ids=core.encode_text(base.prompt(r,form));target=core.encode_text(words[r['y']])
                req(len(target)==2 and not set(target)&set(ids),'targets absent from source')
                for i in ids:core.get_vec64(i)
        snap=core.export_runtime_state();pin=data_sha256(snap);tstate=torch.random.get_rng_state().clone()
        py=random.getstate();npr=np.random.get_state()
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False)
            torch.random.set_rng_state(tstate);random.setstate(py);np.random.set_state(npr)
            req(data_sha256(core.export_runtime_state())==pin,'same initial native state')
        def make_reader(stage):
            fit=[r for r in rows if r['split']=='fit' and (stage=='B' or r['stage']=='A')]
            cal=[r for r in rows if r['split']=='cal' and (stage=='B' or r['stage']=='A')]
            return ChemReader.fit(geo,'factorized',WIDTH,[fr[tuple(r['key'])]for r in fit],np.array([r['y']for r in fit]),
                                  [fr[tuple(r['key'])]for r in cal],np.array([r['y']for r in cal]))
        d.update(initial_pin=pin,status='running');save()
        for arm in arms:
            arm_basis=basis if basis_by_arm is None else basis_by_arm[arm]
            restore();ar=dict(status='active',stages={});d['arms'][arm]=ar;save()
            previous=None
            for stage,train,cases,waves in [('A',a_train,casesA,a_waves),('B',b_train,casesA+casesB,1)]:
                rd=make_reader(stage)
                provider=PilotProvider(rd) if provider_factory is None else provider_factory(stage,arm,seed,geo,rows,fr,previous,eos_id=int(core.eos_token_id))
                logs=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]}
                rec=dict(status='training',train_ticks=0,weights=[],operator_bytes=provider.nbytes);ar['stages'][stage]=rec
                tick=int(core.chemistry.tick);provider.training=True
                with contextlib.nullcontext():  # unmodified native readout (phase hook rejected pilot B)
                    with scoped(core,provider,frames,arm_basis,arm,logs,timing,sham):
                        for wave in range(waves):
                            rr=np.random.default_rng(seed+500+wave+(100 if stage=='B' else 0))
                            schedule=[train[i]for _ in range(2)for i in rr.permutation(len(train))]
                            pairs=[TokenizedDialogPair('blue-operator-source',core.encode_text(base.prompt(r,0)),core.encode_text(words[r['y']])) for r in schedule]
                            w=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+(a_waves+1 if stage=='B' else 1),training_modules=modules)
                            rec['weights'].append(weights_subset(w));rec['train_ticks']=int(core.chemistry.tick)-tick
                            save();print(seed,arm,stage,'train',rec['train_ticks'],flush=True)
                        req(set(base.prompt(r,0)for r in train)<=set(x['prompt']for x in logs if x.get('kind')=='ca3_prepared'),'native training routed')
                        learned=data_sha256(core.export_runtime_state());rec['learned_pin']=learned
                        before=len(logs);nread=len(timing['reader_ns']);ntick=len(timing['physical_ns'])
                        provider.begin_eval()
                        post=run_native_generation_probe(core,cases,max_tokens=4,max_physical_ticks=15000,max_seconds=420.,release_adaptation=False)
                        req(data_sha256(core.export_runtime_state())==learned,'frozen actual owner eval')
                        rec['evaluation']=post;rec['metrics']=summary_evaluation(post,core,cases)
                        rec['train_transport']=logs[:before];rec['eval_transport']=logs[before:]
                        rec['eval_reader_us']=float(np.median(timing['reader_ns'][nread:])/1000) if len(timing['reader_ns'])>nread else None
                        durations=np.array(timing['physical_ns'][ntick:]);counts=np.array(timing['physical_ticks'][ntick:])
                        rec['eval_timed_ticks']=int(counts.sum()) if len(counts) else 0
                        valid=counts>0
                        rec['eval_physical_ms']=float(np.median(durations[valid]/counts[valid])/1e6) if np.any(valid) else None
                        rec['train_timed_ticks']=sum(timing['physical_ticks'][:ntick]);rec['provider']=provider.report()
                        rec['eval_timed_ns']=int(durations.sum())
                rec['status']='complete';previous=provider;save()
                print(seed,arm,stage,'eval',post['completed_correct'],post['physical_ticks'],rec['metrics'],flush=True)
            if causal and arm in ('adaptive','adaptive_seq'):
                # One held pair per known/new family selected by frozen order,
                # not by observed answer. Same trained W/chemistry/clock/RNG for
                # all three strictly read-only branches.
                panel=tuple(c for family in ('novel_combo','novel_combo_B')
                    for c in [x for x in casesA+casesB if x.family_id==family][:3])
                same=data_sha256(core.export_runtime_state());ar['causal_panel']={}
                for route in ('stock','post','post_sham'):
                    logs=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]}
                    req(data_sha256(core.export_runtime_state())==same,'same counterfactual owner')
                    with scoped(core,previous,frames,arm_basis,route,logs,timing,sham):
                        result=run_native_generation_probe(core,panel,max_tokens=4,max_physical_ticks=4000,max_seconds=180.,release_adaptation=False)
                    req(data_sha256(core.export_runtime_state())==same,'counterfactual read rollback')
                    ar['causal_panel'][route]=dict(evaluation=result,log=logs,timed_ticks=sum(timing['physical_ticks']),pin=same)
                    save()
                # Exact source and preparatory equivalence for all three.
                def prefix_ledger(z):
                    return [{k:v for k,v in x.items() if k not in ('tick',)} for x in z if x.get('kind') in ('ca3_observation','ca3_prepared','prep_tick')]
                ledgers=[prefix_ledger(ar['causal_panel'][route]['log']) for route in ('stock','post','post_sham')]
                req(ledgers[0]==ledgers[1]==ledgers[2],'counterfactual post route modified CA3/preparation')
                ar['causal_panel']['ca3_prep_exact']=True
                req(previous.report()['selector_frozen_during_held'],'counterfactual selector mutation')
                print(seed,arm,'same-owner counterfactual',[(r,ar['causal_panel'][r]['evaluation']['completed_correct']) for r in ('stock','post','post_sham')],flush=True)
            if histogram_sham and arm in ('adaptive_seq','adaptive_seq_latency') and hasattr(previous,'set_plan_override'):
                original,new,changed=matched_plan_shuffle(ar['stages']['B']['eval_transport'])
                if not new:
                    ar['histogram_sham']=dict(status='abstained_single_plan',original=original,changed=0)
                else:
                    same=data_sha256(core.export_runtime_state());logs=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]}
                    previous.set_plan_override(new)
                    try:
                        with scoped(core,previous,frames,arm_basis,'post',logs,timing,sham):
                            result=run_native_generation_probe(core,casesA+casesB,max_tokens=4,max_physical_ticks=15000,max_seconds=420.,release_adaptation=False)
                    finally:previous.set_plan_override(None)
                    req(data_sha256(core.export_runtime_state())==same,'same-owner plan shuffle rollback')
                    observed={r['frame']:r['plan']for r in logs if r.get('kind')=='post_read' and r.get('pos')==0}
                    req(observed==new,'matched plan assignment did not reach actual post path')
                    req(Counter(observed.values())==Counter(original.values()),'matched plan histogram')
                    def prep(z):return [r for r in z if r.get('kind')in ('ca3_observation','ca3_prepared','prep_tick')]
                    req(prep(logs)==prep(ar['stages']['B']['eval_transport']),'plan shuffle changed CA3/prep')
                    req(previous.report()['selector_frozen_during_held'],'plan shuffle selector mutation')
                    ar['histogram_sham']=dict(status='complete',original=original,shuffled=new,changed=changed,actual_plan_hist=dict(Counter(observed.values())),
                        ca3_prep_exact=True,evaluation=result,log=logs,timed_ticks=sum(timing['physical_ticks']),pin=same)
                    print(seed,arm,'same-owner histogram-sham',changed,'of',len(original),result['completed_correct'],flush=True)
                save()
            ar['status']='complete';save()
        d['status']='complete';restore();d['restored_exact']=True;save()
    except BaseException as e:
        d.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arms',nargs='+',default=PILOT_ARMS);p.add_argument('--full',action='store_true');p.add_argument('--a-waves',type=int,choices=(2,3,4),default=2);p.add_argument('--causal',action='store_true');a=p.parse_args()
    run(a.seed,a.assets,a.out,arms=a.arms,compact=not a.full,a_waves=a.a_waves,causal=a.causal)
