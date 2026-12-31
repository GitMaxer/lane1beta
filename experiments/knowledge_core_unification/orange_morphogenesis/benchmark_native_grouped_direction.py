"""M269: native free directional response with current grouped HKB M.
Physical forecast is cross-fitted by FIT actor; no target label enters M.
Two independent 47D directions (past state, predicted correction) embedded
isometrically in the rich 256D input. FIT-only magnitude scale; controls
retain identical physical prior while replacing only correction. Real native
staged spiking learning with full vocabulary, not an output/answer hook.
Run ONLY in explicitly materialized unqualified native candidate lab.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_grouped_derived_field import actual_group_packets
from .benchmark_kit_prospective_field_probe import select_panels
from .grouped_derived_field import GroupedDerivedField
from .derived_experience_field import signed
from .local_dendritic_intervention import pin
from .physical_branch_chart import PhysicalBranchChart
from .observable_feature_probe import fit_observable
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair

def physical_models(seed,rs,X,Y,B,G,C,chart_mode='dense'):
    owner,mapping,prior,target,fit,cal,held,sets,receipts,qual=actual_group_packets(seed,rs,X,Y,B,G,C)
    fi=np.flatnonzero(np.isin(G,sets[0]));train=select_panels(seed+269001,Y,G,fi,12);test=select_panels(seed+269002,Y,G,held,4)
    if len(train)<16 or len(test)<6 or len(set(np.sign(Y[train,-1])))!=2 or len(set(np.sign(Y[test,-1])))!=2:return None
    assert not set(G[train])&set(G[test]);groups=set(G[train]);all_receipts=tuple(receipts)
    # Build forecast from current exact HKB packets. Every training query
    # gets the model excluding every FIT packet from its actor. CAL actor
    # sets remain distinct and all HELD actors excluded.
    corrections={};models={};model_pins={}
    for group in sorted(groups):
        keep=tuple(mapping[i] for a in fit+cal for i in a if G[i]!=group);assert len(keep)<len(all_receipts)
        model=GroupedDerivedField(owner,keep,**qual);ids=train[G[train]==group];models[str(group)]=model;model_pins[str(group)]=model.model_pin
        for i in ids:corrections[int(i)]=model.predict(owner,prior[i],expected_generation=owner.digest())-prior[i]
    full=GroupedDerivedField(owner,all_receipts,**qual)
    for i in test:corrections[int(i)]=full.predict(owner,prior[i],expected_generation=owner.digest())-prior[i]
    # FIT-only group-weighted observed magnitude for concatenated past+true
    # residual. It is not a forecast target feature and never sees HELD.
    _,body=owner.views();norm=[];g=[];before=[];resid=[];cal_before=[];cal_resid=[];cal_groups=[]
    for receipt in full._receipts:
        o=body._active[receipt[0]][1];q=signed(o.before);z=signed(o.after)-q
        if o.partition=='fit':before.append(q);resid.append(z);g.append(o.group)
        elif o.partition=='validate':cal_before.append(q);cal_resid.append(z);cal_groups.append(o.group)
    U=V=None
    if chart_mode!='dense':
        # Common prior and correction branch axes from actual CAL packets
        # only; no FIT query teacher or yaw class label is an axis target.
        _,cr,cc=np.unique(cal_groups,return_inverse=True,return_counts=True);cw=1./cc[cr]
        def basis(x):
            x=np.stack(x)
            if chart_mode=='yaw':
                # Explicit task-sensor gold route diagnostic, not native
                # semantic routing: preserve physical yaw coordinate itself
                # (no sign/answer label) and six orthogonal CAL PCA axes.
                _,a=np.linalg.eigh(x[:,:46].T@(x[:,:46]*cw[:,None]));v=np.zeros((47,7));v[-1,0]=1.;v[:46,1:]=a[:,::-1][:,:6]
            else:
                _,v=np.linalg.eigh(x.T@(x*cw[:,None]));v=v[:,::-1][:,:7].copy()
            for k in range(7):
                if v[np.argmax(abs(v[:,k])),k]<0:v[:,k]*=-1
            return v
        U=basis(cal_before);V=basis(cal_resid)
    for q,z in zip(before,resid):norm.append(np.linalg.norm(np.r_[q,z] if U is None else np.r_[q@U,z@V]))
    n=np.asarray(norm);_,rev,count=np.unique(g,return_inverse=True,return_counts=True);w=1./count[rev];ix=np.argsort(n,kind='stable');c=np.cumsum(w[ix]);bound=max(float(n[ix[min(int(np.searchsorted(c,.9*c[-1],side='left')),len(n)-1)]]),1e-8)
    assert owner.digest()==qual['expected_generation'];return dict(owner=owner,prior=prior,train=train,test=test,corrections=corrections,models=models,full=full,pins=model_pins,bound=bound,groups=len(groups),source_receipts=len(all_receipts),held_groups=len(set(G[test])),full_rank=full.rank,U=U,V=V)

def run(core,seed,rs,X,Y,B,G,C,window_mode="baseline",novel_audit=True,chart_mode="dense",diagnostic_only=False,source_dwell=0,trace_ladder=False):
    if trace_ladder and not diagnostic_only:raise ValueError("trace ladder is diagnostic only")
    if type(source_dwell)is not int or not 0<=source_dwell<=32:raise ValueError("bounded source dwell")
    if chart_mode not in ("dense","segregated","mixed","yaw"):raise ValueError("chart mode")
    if window_mode not in ("baseline","full","recover"):raise ValueError("native window mode")
    recovery=2 if window_mode=="recover" else 0
    if window_mode!="baseline":core.life.cfg.language_full_window=True;core.life.cfg.validate_controls()
    m=physical_models(seed,rs,X,Y,B,G,C,chart_mode)
    if m is None:return dict(seed=seed,qualified=False,reason='insufficient balanced source groups')
    train,test=m['train'],m['test'];prior=m['prior'];D=m['corrections'];owner=m['owner'];generation=owner.digest();rng=np.random.default_rng(seed+269003);P,_=np.linalg.qr(rng.normal(size=(256,94)),mode='reduced');assert np.max(abs(P.T@P-np.eye(94)))<1e-12;chart=PhysicalBranchChart(seed+269004);permutation=np.arange(14) if chart_mode!='mixed' else np.array([0,7,1,8,2,9,3,10,4,11,5,12,6,13])
    def correction(i):
        model=m['models'][str(G[i])] if i in train else m['full'];z=model.predict(owner,prior[i],expected_generation=generation)-prior[i];np.testing.assert_array_equal(z,D[int(i)]);return z
    def vector(q,d):
        if chart_mode=="dense":return np.r_[q,d]@P.T
        return chart.encode(np.r_[q@m["U"],d@m["V"]][permutation])
    def actual(i):return vector(prior[i],correction(i))
    def fit_scale(v):return 2./max(m['bound'],float(np.linalg.norm(v)))
    prompt='What will be the direction of rotation?';sids=core.encode_text(prompt);texts={-1:'negative rotation',1:'positive rotation'};targets={s:core.encode_text(t) for s,t in texts.items()};assert all(len(z)==2 for z in targets.values())
    columns=core.moe_cortex.columns;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False
    def rich(v,scale=None):
        n=float(np.linalg.norm(v));scale=fit_scale(v) if scale is None else float(scale);gain=max(1e-8,min(2.,n*scale));assert gain<=2.
        for c in columns:
            d=c.dendrite;x=torch.as_tensor(v,dtype=d.w_syn.dtype,device=d.w_syn.device);d.set_rich(x,absent=n<=1e-12);d.gain=gain
        return gain
    for k,c in enumerate(columns):
        c.dendrite=FrozenSourceAfferent(c.dendrite,torch.as_tensor(actual(train[0]),dtype=c.dendrite.w_syn.dtype),seed=seed+269031+k,gain=2.)
        if chart_mode!='dense':chart.configure(c.dendrite,k,norm=1.25)
    fixed=[pin(c.dendrite.w_syn) for c in columns]
    def learning(enabled):core.learning_enabled=enabled;core.life.learning_enabled=enabled;core.spiking_language_loop.learning_enabled=enabled
    learning(False);rich(np.zeros(256));warm=0.
    for q in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    def integrate_source(query):
        if source_dwell:
            cue=core.compute_stimulus_vec64(core.encode_text(query))
            for _ in range(source_dwell):core._single_tick_cortical_step(cue,hippocampal_learning_override=False)
    learning(True);training=[]
    for wave,final in enumerate((False,False,False,True,True),1):
        up=events=0;t0=int(core.chemistry.tick)
        for i in rng.permutation(train):
            rich(actual(i))
            if source_dwell:learning(False);integrate_source(prompt);learning(True)
            sign=1 if Y[i,-1]>0 else -1;r=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('KIT-grouped-prospective-physical-rotation',list(sids),list(targets[sign]),quality_reward_hint=2.8,is_final=final)],wave_idx=wave,training_modules=('spiking',),mesh_recovery_extra_windows=recovery);up+=int(r.get('spiking_token_updates',0));events+=int(r.get('spiking_mesh_winner_tokens',0))
        assert fixed==[pin(c.dendrite.w_syn) for c in columns]
        training.append(dict(wave=wave,final=final,updates=up,mesh_events=events,physical_ticks=int(core.chemistry.tick)-t0));print(seed,'training',training[-1],flush=True)
    learning(False);assert len(core.spiking_language_loop.token_ids)==50257
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();owners=[c.dendrite for c in columns]
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest()
    def first_decision(query,v,scale,capture_numeric=False,capture_receipts=False):
        restore();rich(v,scale);integrate_source(query)
        if capture_receipts:core.moe_cortex.capture_cell_contacts=True;core.moe_cortex.capture_query_integration=True
        cue=core.compute_stimulus_vec64(core.encode_text(query));q,poles,_=core._prepare_language_query(query,cue,use_ngrams=False,fast=True);q=core._decoder_query(q,poles);tokens,logits,out,l5=core._language_token_distribution(q,[],0,mesh_recovery_extra_windows=recovery)
        event=bool(((getattr(core,'last_token_evidence_trace',[]) or [{}])[-1]).get('mesh_event_available',False) and logits.numel() and len(tokens)==logits.numel());ranks={}
        for k,t in [(str(s),v[0]) for s,v in targets.items()]:
            col=tokens.index(t) if event and t in tokens else None;ranks[k]=dict(rank=int(1+(logits>logits[col]).sum()+(logits[:col]==logits[col]).sum()) if col is not None else None,score=float(logits[col]) if col is not None else None)
        feat=core.spiking_language_loop.last_features.detach().float().cpu().numpy().reshape(-1).copy();meta=dict(event=event,ranks=ranks,feature_norm=float(np.linalg.norm(feat)),feature_sha=__import__('hashlib').sha256(feat.tobytes()).hexdigest())
        if trace_ladder:
            frames=tuple(out.zone_event_frames)
            if not frames:raise ValueError('missing physical token frames')
            import hashlib
            meta['mesh_sha']=hashlib.sha256(torch.stack([f.mesh_activity.detach().cpu() for f in frames]).numpy().tobytes()).hexdigest()
            meta['soma_sha']=hashlib.sha256(torch.stack([f.spikes_by_zone.detach().cpu() for f in frames]).numpy().tobytes()).hexdigest()
            if capture_receipts:
                from ziwago.cognition.language.speech_trace import grounded_zone_trace,source_clock_binding
                from ziwago.cognition.language.cell_binding import bind_contacts,bind_voltage
                from torch.nn import functional as TF
                def pool(z):
                    z=z.detach().float().cpu().reshape(len(z),-1);return TF.adaptive_avg_pool1d(z.T.unsqueeze(0),4).reshape(-1).numpy().copy()
                def arr(x):return x.detach().float().cpu().numpy().reshape(-1).copy()
                mass=torch.stack([f.cell_source_mass for f in frames]);spikes=torch.stack([f.spikes_by_zone for f in frames]);mesh=torch.stack([f.mesh_activity for f in frames]);src=torch.stack([f.mesh_final_source for f in frames]);zonal=mesh*(src>=0);source_address=torch.stack([mesh*(src==k) for k in range(len(columns))],dim=1)
                ladder=dict(raw_soma=pool(spikes),raw_final_zonal=pool(zonal),raw_source_address=pool(source_address),raw_source_mass=pool(mass),raw_mesh=pool(mesh),grounded_ff=arr(grounded_zone_trace(frames,n_zones=len(columns),width=64,bins=core.spiking_language_loop.temporal_bins,expected_population=core.spiking_language_loop.mesh_population_size)),population_bins=arr(core.spiking_language_loop.last_mesh_population_bins),mesh_vector_bins=arr(core.spiking_language_loop.last_mesh_vector_bins),source_clock=arr(source_clock_binding(frames,core.spiking_language_loop.mesh_vector_encoder,core.spiking_language_loop.temporal_encoder)),cell_contact=arr(bind_contacts(frames)),voltage_contact=arr(bind_voltage(frames,representation='contact')),voltage_carrier=arr(bind_voltage(frames,representation='carrier')))
                return meta,feat,ladder
        return (meta,feat) if capture_numeric else meta
    def wrong_index(i):
        # Same partition, deterministic independent actor; no future label.
        ids=train if i in train else test
        j=list(ids).index(i)
        for offset in range(1,len(ids)):
            k=ids[(j+offset)%len(ids)]
            if G[k]!=G[i]:return k
        raise ValueError('no independent actor control')
    if diagnostic_only:
        # Actual event-bearing native feature comparison, not a new output
        # head. FIT actor cross-validation and detached held probes only.
        ids=np.r_[train,test];n=len(train);T=np.sign(Y[ids,-1]);group=G[train];F={k:[] for k in ('actual','prior_only','wrong_residual','zero_m')};E={k:[] for k in F};ranks={k:[] for k in F};L={k:[] for k in F};parity=False
        try:
            for i in ids:
                q=prior[i];d=correction(i);v=vector(q,d);scale=fit_scale(v);w=correction(wrong_index(i));norm=lambda z:np.linalg.norm(z if chart_mode=='dense' else z@m['V']);w=w*norm(d)/max(norm(w),1e-12)
                fields={'actual':v,'prior_only':vector(q,np.zeros(47)),'wrong_residual':vector(q,w),'zero_m':np.zeros(256)}
                for name,field in fields.items():
                    if trace_ladder:
                        if not parity:
                            before,bf=first_decision(prompt,field,scale,True,False);meta,feature,ladder=first_decision(prompt,field,scale,True,True);assert before==meta;np.testing.assert_array_equal(bf,feature);parity=True
                        else:meta,feature,ladder=first_decision(prompt,field,scale,True,True)
                        L[name].append(ladder)
                    else:meta,feature=first_decision(prompt,field,scale,True)
                    F[name].append(feature);E[name].append(meta['event']);ranks[name].append(meta['ranks'])
                print(seed,'feature audit',len(F['actual']),flush=True)
            F={k:np.stack(z) for k,z in F.items()};E={k:np.asarray(z,dtype=bool) for k,z in E.items()}
            F['actual_minus_prior']=F['actual']-F['prior_only'];E['actual_minus_prior']=E['actual']&E['prior_only'];F['wrong_minus_prior']=F['wrong_residual']-F['prior_only'];E['wrong_minus_prior']=E['wrong_residual']&E['prior_only']
            reports={}
            def audit(A,events):
                keep=events[:n];hit=covered=0
                for g in sorted(set(group)):
                    tr=(group!=g)&keep;te=(group==g)&keep
                    if not tr.any() or not te.any():continue
                    probe=fit_observable(A[:n][tr],T[:n][tr]);y,_,ok=probe.predict(A[:n][te]);hit+=int(((y==T[:n][te])&ok).sum());covered+=int(ok.sum())
                if not keep.any():return None,dict(rank=0,fit_cv_correct=0,fit_cv_coverage=0,held_correct=0,held_coverage=0)
                probe=fit_observable(A[:n][keep],T[:n][keep]);y,_,ok=probe.predict(A[n:]);ok=ok&events[n:];return probe,dict(rank=probe.basis.shape[1],fit_cv_correct=hit,fit_cv_coverage=covered,held_correct=int(((y==T[n:])&ok).sum()),held_coverage=int(ok.sum()))
            probes={}
            for name,A in F.items():
                p,r=audit(A,E[name]);probes[name]=p;r.update(fit_events=int(E[name][:n].sum()),held_events=int(E[name][n:].sum()));reports[name]=r
            cross={}
            for a,b in [('actual','prior_only'),('actual','wrong_residual'),('actual_minus_prior','wrong_minus_prior')]:
                p=probes[a]
                if p is None:cross[a+'__'+b]=dict(correct=0,coverage=0);continue
                y,_,ok=p.predict(F[b][n:]);ok=ok&E[b][n:];cross[a+'__'+b]=dict(correct=int(((y==T[n:])&ok).sum()),coverage=int(ok.sum()))
            distance={k:float(np.mean(np.linalg.norm(F['actual']-F[k],axis=1))) for k in ('prior_only','wrong_residual','zero_m')}
            ladder_report={}
            if trace_ladder:
                for name in L['actual'][0]:
                    A={k:np.stack([z[name] for z in v]) for k,v in L.items()};row={};probes2={}
                    for k,Z in A.items():probes2[k],row[k]=audit(Z,E[k])
                    p=probes2['actual'];ctrl={}
                    for k in ('prior_only','wrong_residual','zero_m'):
                        if p is None:ctrl[k]=dict(correct=0,coverage=0);continue
                        y,_,ok=p.predict(A[k][n:]);ok=ok&E[k][n:];ctrl[k]=dict(correct=int(((y==T[n:])&ok).sum()),coverage=int(ok.sum()))
                    row['cross']=ctrl;row['mean_actual_distance']={k:float(np.mean(np.linalg.norm(A['actual']-A[k],axis=1))) for k in ('prior_only','wrong_residual','zero_m')};ladder_report[name]=row
            return dict(seed=seed,qualified=True,diagnostic_only=True,source_dwell=source_dwell,window_mode=window_mode,chart_mode=chart_mode,source_receipts=m['source_receipts'],train=len(train),held=len(test),fit_training_groups=m['groups'],held_groups=m['held_groups'],training=training,full_vocab=len(core.spiking_language_loop.token_ids),warm_spikes=warm,first_feature_reports=reports,cross=cross,mean_feature_distance=distance,full_ranks=ranks,rollback_exact=True,trace_ladder=ladder_report,capture_parity=parity)
        finally:restore()
    trials=[]
    try:
        sample=list(test)+[next(i for i in train if Y[i,-1]<0),next(i for i in train if Y[i,-1]>0)]
        for i in sample:
            sign=1 if Y[i,-1]>0 else -1;d=correction(i);q=prior[i];v=vector(q,d);scale=fit_scale(v);w=correction(wrong_index(i));norm=lambda z:np.linalg.norm(z if chart_mode=='dense' else z@m['V']);w=w*norm(d)/max(norm(w),1e-12);op=next(j for j in test if G[j]!=G[i] and np.sign(Y[j,-1])==-sign);opd=correction(op);opd=opd*norm(d)/max(norm(opd),1e-12)
            # Preserve exact prior channel and physical scale for residual
            # controls. Opposite-sign actor chosen by teacher only for audit.
            f={'actual':v,'prior_only':vector(q,np.zeros(47)),'zero_m':np.zeros(256),'wrong_residual':vector(q,w),'opposite_residual':vector(q,opd)}
            row=dict(split='held' if i in test else 'fit',expected=texts[sign],predicted_numeric_sign_correct=bool(np.sign((q+d)[-1])==sign),prior_sign_correct=bool(np.sign(q[-1])==sign),responses={})
            for name,field in f.items():
                decision=first_decision(prompt,field,scale);restore();gain=rich(field,scale);integrate_source(prompt);r=core.pure_neural_generate_response(prompt,max_tokens=5,use_ngrams=False,enable_multi_hop=False,release_adaptation=False,mesh_recovery_extra_windows=recovery);ans=r.get('pure_weight_generated_response','').strip().lower();row['responses'][name]=dict(text=ans,exact=ans==texts[sign],opposite_exact=ans==texts[-sign],finish=r.get('generation_finish_reason'),eos=bool(r.get('eos_selected',False)),gain=gain,first_decision=decision);assert fixed==[pin(c.dendrite.w_syn) for c in columns]
            # Novel formulation audit is explicitly separate from primary
            # identical-cue controlled test. No train on this formulation.
            if i in test and novel_audit:
                novel='Which direction will the rotation take?';restore();rich(v,scale);integrate_source(novel);r=core.pure_neural_generate_response(novel,max_tokens=5,use_ngrams=False,enable_multi_hop=False,release_adaptation=False,mesh_recovery_extra_windows=recovery);ans=r.get('pure_weight_generated_response','').strip().lower();row['novel_actual']=dict(text=ans,exact=ans==texts[sign],finish=r.get('generation_finish_reason'))
            trials.append(row);print(seed,'audit',len(trials),row['split'],row['expected'],{k:v['text'] for k,v in row['responses'].items()},flush=True)
        return dict(seed=seed,window_mode=window_mode,chart_mode=chart_mode,source_dwell=source_dwell,recovery_extra_windows=recovery,qualified=True,train=len(train),held=len(test),fit_training_groups=m['groups'],held_groups=m['held_groups'],source_receipts=m['source_receipts'],full_rank=m['full_rank'],magnitude_bound=m['bound'],training=training,full_vocab=len(core.spiking_language_loop.token_ids),warm_spikes=warm,results=trials,rollback_exact=True,all_fields_current=owner.digest()==generation)
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=269101);p.add_argument('--window-mode',choices=('baseline','full','recover'),default='baseline');p.add_argument('--no-novel-audit',action='store_true');p.add_argument('--chart-mode',choices=('dense','segregated','mixed','yaw'),default='dense');p.add_argument('--diagnostic-only',action='store_true');p.add_argument('--source-dwell',type=int,default=0);p.add_argument('--trace-ladder',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seed=a.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,seed,rs,X,Y,B,G,C,a.window_mode,not a.no_novel_audit,a.chart_mode,a.diagnostic_only,a.source_dwell,a.trace_ladder)
    finally:core.close()
    a.out.write_text(json.dumps(dict(scope='native free prospective direction generation from grouped current HKB packets, cross-fitted actors, isometric physical prior and correction, identical BPE query held controls and separate novel formulation, no decoder manipulation',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,window_mode=a.window_mode,chart_mode=a.chart_mode,result=r,complete=True),indent=2,sort_keys=True)+'\n')
