"""Experimental fixed-W sensitivity-calibrated HKB -> physical transport.

This stage has NO lexical task labels or answer IDs at calibration. It estimates
a finite-contrast (not differentiable) physical response operator from actual
Flat first-token windows on a source-disjoint prompt inventory, then aligns
observed source-resonance covariance with the measured native-feature
sensitivity. All fitted lifts are isometric 24->64, preserving source Gram.
CAL tangent-complement makes whole CAL presented Gram matched; held raw cues
may leave that subspace, so actual held Gram difference is measured separately.
"""
from __future__ import annotations
import argparse,contextlib,json,random,time,inspect
from functools import wraps
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
import torch
from .native_operator import scoped, combine, f64, GAIN
from .native_operator_bank import build
from ..blue_zone_activation import native as base
from ..blue_zone_activation.geometry import Geometry,Frame
from ..blue_distributed_tangent.gram_sham import unit
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256,hasharray
from ziwago.evaluation.native_generation_probe import _observe_raw_eos

ARMS=('stock','random','sensitive','same_subspace_sham','reverse')
# Distinct source words; identical prompt scaffolding is deliberate.
CAL_FIELDS=(('Victor','Nancy','Peter','Diana','Martin','Grace'),
            ('inspect','count','measure','track','sort','clean'),
            ('factory','studio','office','harbor','river','garage'))
PROBE_DIM=32
N_CAL=6
N_HELD=12

def tangent_basis(cues,seed,width=PROBE_DIM):
    X=np.asarray(cues,dtype=float)
    if X.ndim!=2 or X.shape[1]!=64 or not len(X) or not np.isfinite(X).all():raise ValueError('finite native cues')
    norm=np.linalg.norm(X,axis=1);req(float(norm.min())>1e-12,'nonzero raw native cue')
    U,s,_=np.linalg.svd((X/norm[:,None]).T,full_matrices=True)
    rank=int(np.count_nonzero(s>1e-10*s[0]));other=U[:,rank:]
    if other.shape[1]<width:return None,rank
    q=np.linalg.qr(np.random.default_rng(seed).normal(size=(other.shape[1],width)))[0]
    Q=other@q
    req(np.max(abs(Q.T@Q-np.eye(width)))<1e-10 and np.max(abs(X@Q))<1e-9,'CAL tangent geometry')
    return Q,rank

def learn_lifts(Q,source,contrasts,valid,seed):
    """Orthogonal transport from source covariance and valid physical contrasts.

    Missing actual event pairs are counted and zeroed, never fabricated. Refuse
    if availability or measured sensitivity rank is inadequate. No labels.
    """
    Q=np.asarray(Q,float);R=np.asarray(source,float);D=np.asarray(contrasts,float);V=np.asarray(valid,bool)
    if Q.ndim!=2 or Q.shape[0]!=64 or Q.shape[1]<24 or R.ndim!=2 or R.shape[1]!=24:
        raise ValueError('typed source and physical probe dimensions')
    if D.ndim!=3 or D.shape[:2]!=V.shape or D.shape[1]!=Q.shape[1] or not np.isfinite(D).all() or not np.isfinite(R).all():
        raise ValueError('aligned finite actual responses')
    if float(V.mean())<.60:return None,dict(status='abstain_event_pairs',valid=int(V.sum()),total=int(V.size))
    # Center source response covariance. Physical sensitivity uses only
    # actual eventful pairs' normalized feature contrast, no target names.
    R=R-R.mean(0)
    Sr=R.T@R/max(1,len(R))
    D=D*V[...,None]
    Sj=sum(x@x.T for x in D)/len(D)
    er,Vr=np.linalg.eigh(Sr);ej,Vj=np.linalg.eigh(Sj)
    er=er[::-1];Vr=Vr[:,::-1];ej=ej[::-1];Vj=Vj[:,::-1]
    rankr=int(np.count_nonzero(er>max(1e-12,er[0]*1e-8)))
    rankj=int(np.count_nonzero(ej>max(1e-12,ej[0]*1e-8)))
    if rankr<6 or rankj<8:return None,dict(status='abstain_rank',source_rank=rankr,physical_rank=rankj,valid=int(V.sum()),total=int(V.size))
    rng=np.random.default_rng(seed)
    P=Q@Vj[:,:24]
    O=np.linalg.qr(rng.normal(size=(24,24)))[0]
    random_basis=(Q@np.linalg.qr(rng.normal(size=(Q.shape[1],24)))[0]).T
    lifts=dict(random=random_basis,sensitive=Vr@P.T,same_subspace_sham=Vr@O@P.T,reverse=Vr@P[:,::-1].T)
    S64=Q@Sj@Q.T
    objective={k:float(np.trace(Sr@L@S64@L.T)) for k,L in lifts.items()}
    for k,L in lifts.items():
        req(np.max(abs(L@L.T-np.eye(24)))<1e-10,'lift must preserve source Gram')
    req(np.max(abs(lifts['sensitive'].T@lifts['sensitive']-lifts['same_subspace_sham'].T@lifts['same_subspace_sham']))<1e-10,'same subspace sham')
    req(objective['sensitive']>=max(objective.values())-1e-10,'covariance alignment objective')
    return lifts,dict(status='trained_transport_not_native_gain',source_rank=rankr,physical_rank=rankj,
        valid=int(V.sum()),total=int(V.size),source_eigenvalues=er.tolist(),physical_eigenvalues=ej.tolist(),objective=objective)

class DirectionProvider:
    # Constant exploratory intervention; not a knowledge or answer output.
    training=False;nbytes=0
    def read(self,frame,atp,ado,pos):
        r=np.zeros((8,3));r[0,0]=1
        return r,dict(plan='physical_calibration_direction',pages=[],g=[])
    def finish(self,*args):pass
    def observe(self,*args):pass
    def start_query(self):pass

@contextlib.contextmanager
def observe_feature(core):
    """Observe actual input, emitted native feature and physical physiology."""
    C=type(core);comp0=C._language_token_components;tx0=C._transmit_temporal_vector
    state={'active':False,'rows':[]}
    @wraps(comp0)
    def comp(self,q,prefix,pos,*args,**kw):
        if self is not core:return comp0(self,q,prefix,pos,*args,**kw)
        req(pos==0 and not prefix and not state['active'],'only native onset calibration')
        row=dict(pos=int(pos),tick_before=int(core.chemistry.tick),atp_before=core.chemistry.zone_atp.detach().float().cpu().numpy().tolist(),
               ado_before=core.chemistry.zone_ado.detach().float().cpu().numpy().tolist())
        state.update(active=True,current=row)
        try:
            result=comp0(self,q,prefix,pos,*args,**kw)
            out=result[1];scores=result[0].get('mesh_decoder')
            feature=core.spiking_language_loop.last_features.detach().float().cpu().numpy().copy()
            req(feature.ndim==1 and np.isfinite(feature).all(),'actual finite native features')
            row.update(feature=feature.tolist(),feature_hash=hasharray(feature),eventful=bool(core.spiking_language_loop.last_spike_nonzero),
              actual_vocab=int(scores.numel()) if scores is not None else None,score_hash=hasharray(scores.detach().float().cpu().numpy()) if scores is not None else None,
              tick_after=int(core.chemistry.tick),atp_after=core.chemistry.zone_atp.detach().float().cpu().numpy().tolist(),
              ado_after=core.chemistry.zone_ado.detach().float().cpu().numpy().tolist(),
              spike_count=float(out.spike_count_window.sum()))
            req('raw'in row and 'transmitted'in row,'actual temporal vector not observed')
            state['rows'].append(row)
            return result
        finally:state.update(active=False,current=None)
    @wraps(tx0)
    def tx(self,x):
        if self is not core or not state['active']:return tx0(self,x)
        row=state['current'];req('raw'not in row,'duplicate onset vector')
        row['raw']=f64(x).tolist();out=tx0(self,x);row['transmitted']=f64(out).tolist();return out
    C._language_token_components=comp;C._transmit_temporal_vector=tx
    try:yield state['rows']
    finally:C._language_token_components=comp0;C._transmit_temporal_vector=tx0

def physical_onset(core,prompt,frame,provider,basis,arm):
    """No accepted answer or target. Production first-token raw distribution."""
    tick=int(core.chemistry.tick);query_atp_before=core.chemistry.zone_atp.detach().float().cpu().numpy().tolist();query_ado_before=core.chemistry.zone_ado.detach().float().cpu().numpy().tolist();logs=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]}
    with core.evaluation_context():
        with scoped(core,provider,{prompt:frame},basis,arm,logs,timing,np.eye(64)):
            with observe_feature(core) as observed:
                with _observe_raw_eos(core,strict=True,recovery_cap=0) as receipts:
                    result=core.pure_neural_generate_response(prompt,max_tokens=1,use_ngrams=False,
                         beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False)
                end=int(core.chemistry.tick)
                req(len(receipts)==len(observed)==1,'one actual native onset distribution')
                req(result.get('generation_route')=='beam_decoder' and result.get('main_beam_entered') is True
                    and result.get('online_dopamine_imprinted_tokens')==0,'native no-learning route')
                req(receipts[0]['vocabulary']==len(core.spiking_language_loop.token_ids)==50257,'actual full vocabulary')
                r=observed[0];r.update(physical_ticks=end-tick,receipt={k:receipts[0][k]for k in
                    ('tick_before','tick_after','frame_ticks','eventful','vocabulary','argmax')},
                    logs=logs,clock_ledger=sum(timing['physical_ticks']),query_atp_before=query_atp_before,query_ado_before=query_ado_before,
                    query_atp_after=core.chemistry.zone_atp.detach().float().cpu().numpy().tolist(),query_ado_after=core.chemistry.zone_ado.detach().float().cpu().numpy().tolist())
                req(r['physical_ticks']==r['clock_ledger'],'actual tick ledger')
    req(int(core.chemistry.tick)==tick,'physical onset rollback')
    return r

def normalized_feature(r):
    a=np.asarray(r['feature'],float);n=np.linalg.norm(a)
    return a/max(n,1e-12) if r['eventful'] else np.zeros_like(a)

def gram(x):return np.asarray(x)@np.asarray(x).T

def cka(X,Y):
    X=np.asarray(X,float);Y=np.asarray(Y,float)
    X=X-X.mean(0);Y=Y-Y.mean(0)
    A=gram(X);B=gram(Y);den=float(np.linalg.norm(A)*np.linalg.norm(B))
    return float(np.sum(A*B)/den) if den>1e-15 else None

def physical_summary(rows,source):
    A=np.stack([normalized_feature(r)for r in rows])
    return dict(n=len(rows),actual_ticks=sum(r['physical_ticks']for r in rows),
         actual_events=sum(r['eventful']for r in rows),unique_features=len({r['feature_hash']for r in rows}),
         unique_raw_scores=len({r['score_hash']for r in rows}),cka_source_native=cka(source,A),
         median_signed_atp_delta=float(np.median([sum(r['atp_after'])-sum(r['atp_before'])for r in rows])),
         median_signed_ado_delta=float(np.median([sum(r['ado_after'])-sum(r['ado_before'])for r in rows])),
         median_query_signed_atp_delta=float(np.median([sum(r['query_atp_after'])-sum(r['query_atp_before'])for r in rows])),
         median_query_signed_ado_delta=float(np.median([sum(r['query_ado_after'])-sum(r['query_ado_before'])for r in rows])),
         mean_native_spike_count=float(np.mean([r['spike_count']for r in rows])))

def run(seed,assets,out,probe_dim=PROBE_DIM,n_cal=N_CAL,n_held=N_HELD):
    req(24<=probe_dim<=40 and 4<=n_cal<=6 and 6<=n_held<=48 and n_held%3==0,'bounded prospective probe panel')
    core=base.make_core(seed,assets);geo=Geometry(seed+12150)
    rows,prov=base.corpus(core,seed,'conditional')
    fr={tuple(r['key']):geo.frame(r['roles'],'factorized')for r in rows}
    provider=build('A','strong_fixed',seed,geo,rows,fr,None,eos_id=core.eos_token_id);provider.begin_eval()
    cal=[f'Module {CAL_FIELDS[0][i]} performs {CAL_FIELDS[1][i]} in {CAL_FIELDS[2][i]}. Report the badge.'for i in range(n_cal)]
    # Guard disjoint actual role BPE IDs (shared syntactic scaffold allowed).
    src={int(t)for words in (base.OBJECTS,base.RELATIONS,base.CONTEXTS)for w in words for t in core.encode_text(w)}
    calib={int(t)for words in CAL_FIELDS for w in words[:n_cal]for t in core.encode_text(w)}
    req(not src&calib,'physical calibration role tokens must be source-disjoint')
    held=[r for ctx in range(3) for r in sorted([r for r in rows if r['split']=='held' and r['stage']=='A' and r['key'][2]==ctx],key=lambda x:x['key'])[:n_held//3]]
    req(len(held)==n_held,'balanced held source inventory')
    d=dict(seed=seed,status='preflight',source=prov,cal_prompts=cal,source_role_token_ids=sorted(src),
        calibration_role_token_ids=sorted(calib),held_prompts=[base.prompt(r,1)for r in held],probe_dim=probe_dim,
        scope='actual_fixed_W_physical_onset_no_lexical_calibration_target',baselines=[],contrast_rows=[],validation={},
        source_pins={x.name:sha256(x.read_bytes()).hexdigest()for x in Path(__file__).parent.glob('*.py') if x.name in ('native_operator_transport.py','native_operator.py','native_operator_bank.py','engine.py','prepared.py','selector.py','phasors.py','tensor_sketch.py')})
    def save():
        t=out.with_suffix('.tmp');t.write_text(json.dumps(d,allow_nan=False));t.replace(out)
    save()
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete native vocabulary')
        core.configure_online_learning(enabled=False)
        for p in cal+[base.prompt(r,1)for r in held]:
            for i in core.encode_text(p):core.get_vec64(i)
        owner=data_sha256(core.export_runtime_state());W=hasharray(core.spiking_language_loop.w_projector.detach().float().cpu().numpy())
        d.update(status='baseline',owner_pin=owner,projector_pin=W);save()
        dummy=Frame(np.zeros(64),'factorized');dp=DirectionProvider()
        B0=np.zeros((24,64))
        for p in cal:
            r=physical_onset(core,p,dummy,dp,B0,'stock');d['baselines'].append(r)
        X=np.array([r['raw']for r in d['baselines']]);Q,rank=tangent_basis(X,seed+713,width=probe_dim)
        if Q is None:
            d.update(status='abstain_CAL_tangent_rank',rank=rank)
        else:
            d.update(status='contrasts',cal_raw_rank=rank,probe_basis=Q.tolist());save()
            D=[];V=[]
            for i,p in enumerate(cal):
                dj=[];vj=[]
                for j in range(probe_dim):
                    bb=np.zeros((24,64));bb[0]=Q[:,j]
                    plus=physical_onset(core,p,dummy,dp,bb,'post')
                    minus=physical_onset(core,p,dummy,dp,-bb,'post')
                    # Same physical prefill/CA3 across both contrast branches.
                    def prep(r):return [z for z in r['logs']if z.get('kind')in ('ca3_observation','ca3_prepared','prep_tick')]
                    req(prep(plus)==prep(minus)==prep(d['baselines'][i]),'calibration changed native CA3/preparation')
                    req(np.max(abs(np.asarray(plus['raw'])-X[i]))<1e-10 and np.max(abs(np.asarray(minus['raw'])-X[i]))<1e-10,'same raw onset cue')
                    valid=plus['eventful'] and minus['eventful']
                    dj.append((normalized_feature(plus)-normalized_feature(minus))/(2*GAIN) if valid else np.zeros_like(normalized_feature(plus)))
                    vj.append(valid)
                    d['contrast_rows'].append(dict(cal=i,direction=j,plus=plus,minus=minus,valid=valid))
                D.append(np.stack(dj));V.append(vj);save();print(seed,'physical CAL',i+1,'targets absent',sum(vj),'/',probe_dim,flush=True)
            fixed=provider.fixed_plan;reader=provider.readers[fixed]
            # Source covariance from all *FIT/CAL* source frames in A. No
            # actual native target codebook constructed or passed anywhere.
            R=np.stack([reader.read(fr[tuple(r['key'])])[0].reshape(-1)for r in rows if r['stage']=='A' and r['split']in ('fit','cal')])
            lifts,learning=learn_lifts(Q,R,np.stack(D),np.asarray(V),seed+961)
            d['transport_learning']=learning;d['source_plan']=fixed
            if lifts is None:d['status']=learning['status']
            else:
                d['lifts']={k:v.tolist()for k,v in lifts.items()}
                # CAL whole-vector presented Gram qualification using independent
                # resonance vectors projected into the common tangent complement.
                Z=R[:len(X)];base_codes={k:Z@L for k,L in lifts.items()}
                reference=gram(base_codes['random'])
                source_gram=max(float(np.max(abs(gram(z)-reference)))for z in base_codes.values())
                panel={k:np.stack([combine(x,code)[0]for x,code in zip(X,z)])for k,z in base_codes.items()}
                whole=max(float(np.max(abs(gram(z)-gram(panel['random']))))for z in panel.values())
                req(source_gram<1e-9 and whole<1e-9,'CAL matched source and presented Gram')
                d.update(status='validation',source_gram_error=source_gram,cal_presented_gram_error=whole);save()
                for arm in ARMS:
                    L=lifts['random']if arm=='stock' else lifts[arm]
                    ret=[];source=[]
                    for row in held:
                        F=fr[tuple(row['key'])];p=base.prompt(row,1)
                        q=physical_onset(core,p,F,provider,L,'stock'if arm=='stock' else 'post')
                        # Compare source resonance at actual measured pre-cortical
                        # chemistry, not any target. Stock has no injected source;
                        # calculate independently for geometry diagnostic only.
                        # Use the actual torch-measured chemistry values
                        # recorded at the transport boundary; recomputing a
                        # float32 mean in NumPy float64 would break exact replay.
                        native_read=[z for z in q['logs']if z.get('kind')=='post_read']
                        req(len(native_read)==1,'missing actual transport chemistry receipt')
                        atp=float(native_read[0]['atp']);ado=float(native_read[0]['ado'])
                        rs=reader.read(F,atp,ado)[0].reshape(-1)
                        if arm!='stock':
                            req(np.array_equal(rs,np.asarray(native_read[0]['resonance']).reshape(-1)),'actual source resonance receipt mismatch')
                        source.append(rs)
                        ret.append(q)
                    d['validation'][arm]=dict(summary=physical_summary(ret,source),rows=ret,source=np.stack(source).tolist());save()
                    print(seed,arm,d['validation'][arm]['summary'],flush=True)
                def prep(r):return [z for z in r['logs']if z.get('kind')in ('ca3_observation','ca3_prepared','prep_tick')]
                stock=d['validation']['stock']['rows'];ref=d['validation']['random']['rows']
                sr=np.asarray(d['validation']['stock']['source']);held_code_ref=gram(sr@lifts['random'])
                d['validation_parity']={}
                for arm in ARMS[1:]:
                    actual=d['validation'][arm]['rows'];req(all(prep(a)==prep(b)for a,b in zip(stock,actual)),'held CA3/prep parity')
                    req(np.array_equal(sr,np.asarray(d['validation'][arm]['source'])),'held source resonance changed across fixed-W route')
                    delivered=gram([x['transmitted']for x in actual]);refg=gram([x['transmitted']for x in ref])
                    code_error=float(np.max(abs(gram(sr@lifts[arm])-held_code_ref)))
                    req(code_error<1e-9,'held source code Gram mismatch')
                    reads=[z for x in actual for z in x['logs']if z.get('kind')=='post_read']
                    admitted=[z for z in reads if z['admitted']]
                    angle_error=max((abs(z['cos']-float(np.sqrt(1-GAIN**2)))for z in admitted),default=0.)
                    norm_error=max((abs(z['raw_norm']-z['presented_norm'])for z in admitted),default=0.)
                    req(angle_error<1e-9 and norm_error<1e-9,'physical held norm/angle mismatch')
                    d['validation_parity'][arm]=dict(ca3_prep_exact=True,held_transmitted_gram_difference=float(np.max(abs(delivered-refg))),
                        held_code_gram_error=code_error,admitted_reads=len(admitted),norm_error=norm_error,angle_cos_error=angle_error,
                        first_input_hash_changed=sum(hasharray(x['transmitted'])!=hasharray(y['transmitted'])for x,y in zip(stock,actual)),
                        full_scores_changed=sum(x['score_hash']!=y['score_hash']for x,y in zip(stock,actual)))
                m={k:v['summary'] for k,v in d['validation'].items()}
                primary=m['sensitive']['cka_source_native']
                d['qualification']=dict(predeclared='sensitive CKA exceeds stock, random, same-subspace sham and reverse by >=.02, events not worse than each',
                    pass_gate=bool(primary is not None and all(m[x]['cka_source_native'] is not None
                     and primary>=m[x]['cka_source_native']+.02 and m['sensitive']['actual_events']>=m[x]['actual_events']
                     for x in ('stock','random','same_subspace_sham','reverse'))))
                d['status']='complete'
        req(data_sha256(core.export_runtime_state())==owner,'exact calibration owner rollback')
        req(hasharray(core.spiking_language_loop.w_projector.detach().float().cpu().numpy())==W,'fixed native projector W')
        req(provider.report()['selector_frozen_during_held'],'selector untouched during transport calibration')
        d['restored_exact']=True;d['physical_ticks']=sum(x['physical_ticks']for x in d['baselines'])+sum(
            x['plus']['physical_ticks']+x['minus']['physical_ticks']for x in d['contrast_rows'])+sum(
            x['summary']['actual_ticks']for x in d['validation'].values());save()
    except BaseException as e:
        d.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
    return d


def preflight(seed,assets,out):
    """One stock/plus/minus triplet only: physical hook, no fit."""
    core=base.make_core(seed,assets);d=dict(seed=seed,status='preflight',rows={})
    def save():out.write_text(json.dumps(d,allow_nan=False))
    save()
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocabulary')
        core.configure_online_learning(enabled=False)
        prompt=f'Module {CAL_FIELDS[0][0]} performs {CAL_FIELDS[1][0]} in {CAL_FIELDS[2][0]}. Report the badge.'
        for i in core.encode_text(prompt):core.get_vec64(i)
        pin=data_sha256(core.export_runtime_state());w=hasharray(core.spiking_language_loop.w_projector.detach().float().cpu().numpy())
        frame=Frame(np.zeros(64),'factorized');dp=DirectionProvider();basis=np.zeros((24,64))
        stock=physical_onset(core,prompt,frame,dp,basis,'stock');d['rows']['stock']=stock;save()
        Q,_=tangent_basis(np.array([stock['raw']]),seed+11,width=24);basis[0]=Q[:,0]
        d['rows']['plus']=physical_onset(core,prompt,frame,dp,basis,'post');save()
        d['rows']['minus']=physical_onset(core,prompt,frame,dp,-basis,'post');save()
        def prep(r):return [z for z in r['logs']if z.get('kind')in ('ca3_observation','ca3_prepared','prep_tick')]
        req(prep(stock)==prep(d['rows']['plus'])==prep(d['rows']['minus']),'physical hook altered native prep')
        req(data_sha256(core.export_runtime_state())==pin and hasharray(core.spiking_language_loop.w_projector.detach().float().cpu().numpy())==w,'fixed W owner rollback')
        d.update(status='complete_hook_preflight_no_fit',restored_exact=True,physical_ticks=sum(r['physical_ticks']for r in d['rows'].values()),ca3_prep_exact=True)
        save();print(seed,d['status'],d['physical_ticks'],[d['rows'][k]['eventful']for k in ('stock','plus','minus')],flush=True)
    except BaseException as e:
        d.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--probe-dim',type=int,default=PROBE_DIM);p.add_argument('--n-cal',type=int,default=N_CAL);p.add_argument('--n-held',type=int,default=N_HELD);p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    if a.preflight_only:preflight(a.seed,a.assets,a.out)
    else:run(a.seed,a.assets,a.out,a.probe_dim,a.n_cal,a.n_held)
