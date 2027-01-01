"""Balanced physical metric follow-up; reuse measured CAL, fresh HELD only.

New hypothesis after failed max-sensitivity gate. No fresh CAL ticks and no
reusing previous HELD prompts. Same independently calibrated fixed-W owners
12177/12183; this is exploratory fresh-query qualification, not new calibration
owners. All thresholds fixed before any new held response.
"""
from __future__ import annotations
import argparse,json,lzma
from pathlib import Path
from hashlib import sha256
import numpy as np
from .native_operator_transport import physical_onset,normalized_feature,physical_summary,learn_lifts,cka,gram,GAIN,CAL_FIELDS
from .native_operator_bank import build
from ..blue_zone_activation import native as base
from ..blue_zone_activation.geometry import Geometry
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256,hasharray

ARMS=('stock','random','max_sensitive','balanced','balanced_sham','inverse','inverse_sham')
SEEDS=(12177,12183)
MARGIN=.02
ABS_TOL=.02

def read(p):
    p=Path(p);b=p.read_bytes()
    return json.loads(lzma.decompress(b)if p.suffix=='.xz'else b)

def rebuild_calibration(d,source):
    Q=np.asarray(d['probe_basis'],float);n=len(d['cal_prompts']);m=d['probe_dim']
    D=np.zeros((n,m,len(d['contrast_rows'][0]['plus']['feature'])))
    V=np.zeros((n,m),dtype=bool)
    seen=set()
    for r in d['contrast_rows']:
        i,j=int(r['cal']),int(r['direction']);req((i,j)not in seen,'duplicate physical contrast')
        seen.add((i,j));valid=bool(r['valid']);V[i,j]=valid
        if valid:D[i,j]=(normalized_feature(r['plus'])-normalized_feature(r['minus']))/(2*GAIN)
    req(len(seen)==n*m,'complete original actual calibration contrasts')
    lifts,meta=learn_lifts(Q,source,D,V,d['seed']+961)
    req(lifts is not None,'original calibration unavailable')
    for k,W in lifts.items():req(np.max(abs(W-np.asarray(d['lifts'][k])))<1e-9,'original calibration lift did not reproduce')
    return Q,D,V,lifts,meta

def metric_lifts(Q,R,D,V,seed):
    """Fit on original CAL contrasts and source FIT/CAL covariance only."""
    R=np.asarray(R,float);R=R-R.mean(0);Sr=R.T@R/max(1,len(R))
    D=np.asarray(D,float)*np.asarray(V,bool)[...,None];Sj=sum(x@x.T for x in D)/len(D)
    er,Vr=np.linalg.eigh(Sr);Vr=Vr[:,::-1];ej,Vj=np.linalg.eigh(Sj);ej=ej[::-1];Vj=Vj[:,::-1]
    top=ej[:24];topmean=float(np.mean(top))
    req(topmean>1e-12 and float(top.min())>1e-12,'nondegenerate calibrated physical spectrum')
    windows=[]
    for i in range(len(ej)-23):
        e=ej[i:i+24];mean=float(np.mean(e))
        if mean>=.60*topmean and float(e.min())>1e-9*ej[0]:
            windows.append((float(np.std(e)/mean),-mean,i))
    if not windows:return None,dict(status='abstain_no_balanced_subspace')
    cv,negmean,start=min(windows)
    P=Q@Vj[:,start:start+24];Ptop=Q@Vj[:,:24]
    rng=np.random.default_rng(seed)
    O1=np.linalg.qr(rng.normal(size=(24,24)))[0];O2=np.linalg.qr(rng.normal(size=(24,24)))[0]
    # Non-isometric compensation explicitly bounded by condition number <=4.
    # Invertible coordinate lift before fixed-angle radial normalization,
    # not a blanket claim of inverse native physiology.
    geo_mean=float(np.exp(np.mean(np.log(top))))
    gains=np.clip(np.sqrt(geo_mean/top),.5,2.)
    gains=gains/np.sqrt(np.mean(gains**2))
    lifts=dict(balanced=Vr@P.T,balanced_sham=Vr@O1@P.T,
               inverse=Vr@np.diag(gains)@Ptop.T,inverse_sham=Vr@np.diag(gains)@O2@Ptop.T)
    S64=Q@Sj@Q.T
    metrics={}
    for k,L in lifts.items():
        sv=np.linalg.svd(L,compute_uv=False)
        G=L@S64@L.T;e=np.linalg.eigvalsh(G)
        req(np.max(abs(L@np.linalg.pinv(L)-np.eye(24)))<1e-9,'lift not injective at code level')
        metrics[k]=dict(pullback_mean=float(e.mean()),pullback_cv=float(e.std()/max(e.mean(),1e-12)),
            singular_values=sv.tolist(),condition=float(sv.max()/sv.min()),
            source_isometry_error=float(np.max(abs(L@L.T-np.eye(24)))))
    req(np.max(abs(lifts['balanced']@lifts['balanced'].T-np.eye(24)))<1e-10,'balanced map not isometric')
    req(np.max(abs(lifts['balanced'].T@lifts['balanced']-lifts['balanced_sham'].T@lifts['balanced_sham']))<1e-10,'balanced sham subspace')
    req(np.max(abs(lifts['inverse']@lifts['inverse'].T-lifts['inverse_sham']@lifts['inverse_sham'].T))<1e-10,'inverse sham code Gram')
    req(metrics['inverse']['condition']<=4.000001,'inverse compensation exceeds condition cap')
    return lifts,dict(status='trained_metric_candidate_only',balanced_window_start=start,balanced_window_cv=cv,
        balanced_window_mean=-negmean,top_mean=topmean,top_cv=float(top.std()/topmean),
        inverse_gains=gains.tolist(),physical_eigenvalues=ej.tolist(),metric=metrics)

def run(seed,assets,calibration,out):
    d0=read(calibration)
    req(seed in SEEDS and d0['seed']==seed and d0['status']=='complete' and d0['restored_exact'],'completed matching original CAL receipt required')
    # Reuse exact original source implementation, not a drifted dependency.
    root=Path(__file__).parent
    for name,pin in d0['source_pins'].items():
        req((root/name).is_file() and sha256((root/name).read_bytes()).hexdigest()==pin,'original calibrated source dependency mismatch '+name)
    core=base.make_core(seed,assets);geo=Geometry(seed+12150)
    rows,prov=base.corpus(core,seed,'conditional')
    req(prov==d0['source'],'same independent synthetic source inventory')
    fr={tuple(r['key']):geo.frame(r['roles'],'factorized') for r in rows}
    provider=build('A','strong_fixed',seed,geo,rows,fr,None,eos_id=core.eos_token_id);provider.begin_eval()
    req(provider.fixed_plan==d0['source_plan'],'same source operator')
    # Repeat original role-token inventory observation in the same order,
    # including any deterministic tokenizer cache effects.
    src={int(t)for words in (base.OBJECTS,base.RELATIONS,base.CONTEXTS)for w in words for t in core.encode_text(w)}
    calib={int(t)for words in CAL_FIELDS for w in words[:len(d0['cal_prompts'])]for t in core.encode_text(w)}
    req(sorted(src)==d0['source_role_token_ids'] and sorted(calib)==d0['calibration_role_token_ids'],'same disjoint role BPE inventory')
    held=[r for ctx in range(3)for r in sorted([r for r in rows if r['split']=='held'and r['stage']=='A'and r['key'][2]==ctx],key=lambda x:x['key'])[4:8]]
    req(len(held)==12,'balanced fresh held inventory')
    prompts=[base.prompt(r,1)for r in held];req(not set(prompts)&set(d0['held_prompts']),'fresh held overlaps original validation')
    d=dict(seed=seed,status='preflight',original_calibration_sha256=sha256(Path(calibration).read_bytes()).hexdigest(),
        source=prov,original_held=d0['held_prompts'],fresh_held=prompts,new_calibration_ticks=0,validation={},
        scope='new_held_queries_same_fixed_W_calibration_owners_no_native_answer_targets',
        source_pins={x.name:sha256(x.read_bytes()).hexdigest()for x in root.glob('*.py') if x.name in
         ('native_operator_metric.py','native_operator_transport.py','native_operator.py','native_operator_bank.py','engine.py','prepared.py','selector.py','phasors.py','tensor_sketch.py')})
    def save():
        t=out.with_suffix('.tmp');t.write_text(json.dumps(d,allow_nan=False));t.replace(out)
    save()
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocabulary')
        core.configure_online_learning(enabled=False)
        # Reconstruct the original calibration owner's exact cache state.
        # New held fields are not pre-cached; native eval rollback owns them.
        for p in d0['cal_prompts']+d0['held_prompts']:
            for i in core.encode_text(p):core.get_vec64(i)
        pin=data_sha256(core.export_runtime_state());W=hasharray(core.spiking_language_loop.w_projector.detach().float().cpu().numpy())
        req(pin==d0['owner_pin'] and W==d0['projector_pin'],'same exposed fixed-W calibration owner reconstruction')
        d.update(owner_pin=pin,projector_pin=W)
        reader=provider.readers[provider.fixed_plan]
        R=np.stack([reader.read(fr[tuple(r['key'])])[0].reshape(-1)for r in rows if r['stage']=='A'and r['split']in ('fit','cal')])
        Q,D,V,orig,meta=rebuild_calibration(d0,R)
        extra,learning=metric_lifts(Q,R,D,V,seed+1111)
        d['metric_learning']=learning
        if extra is None:
            d['status']=learning['status'];save();return
        lifts={'random':orig['random'],'max_sensitive':orig['sensitive'],**extra}
        d['lifts']={k:x.tolist()for k,x in lifts.items()}
        Z=R[:6];base_codes={k:Z@L for k,L in lifts.items()}
        req(np.max(abs(gram(base_codes['balanced'])-gram(base_codes['random'])))<1e-9 and
            np.max(abs(gram(base_codes['inverse'])-gram(base_codes['inverse_sham'])))<1e-9,'CAL code Gram matched controls')
        d['status']='validation';save()
        for arm in ARMS:
            basis=lifts['random']if arm=='stock'else lifts[arm]
            ret=[];source=[]
            for row,p in zip(held,prompts):
                frame=fr[tuple(row['key'])]
                q=physical_onset(core,p,frame,provider,basis,'stock'if arm=='stock' else 'post')
                reads=[x for x in q['logs']if x.get('kind')=='post_read'];req(len(reads)==1,'one actual transport receipt')
                atp=float(reads[0]['atp']);ado=float(reads[0]['ado']);rs=reader.read(frame,atp,ado)[0].reshape(-1)
                if arm!='stock':req(np.array_equal(rs,np.asarray(reads[0]['resonance']).reshape(-1)),'source resonance actual receipt')
                source.append(rs);ret.append(q)
            d['validation'][arm]=dict(summary=physical_summary(ret,source),rows=ret,source=np.stack(source).tolist());save()
            print(seed,arm,d['validation'][arm]['summary']['cka_source_native'],flush=True)
        stock=d['validation']['stock']['rows'];sr=np.asarray(d['validation']['stock']['source'])
        sx=np.asarray([r['transmitted']for r in stock]);sf=np.stack([normalized_feature(r)for r in stock])
        def prep(r):return [z for z in r['logs']if z.get('kind')in ('ca3_observation','ca3_prepared','prep_tick')]
        d['delta_metrics']={}
        for arm in ARMS[1:]:
            a=d['validation'][arm];ret=a['rows'];req(np.array_equal(sr,np.asarray(a['source'])),'same source geometry all held arms')
            req(all(prep(a)==prep(b)for a,b in zip(stock,ret)),'exact held CA3/prep')
            X=np.asarray([r['transmitted']for r in ret]);F=np.stack([normalized_feature(r)for r in ret])
            I=X-sx;P=F-sf;L=lifts[arm];reads=[z for q in ret for z in q['logs']if z.get('kind')=='post_read']
            admitted=[z for z in reads if z['admitted']]
            d['delta_metrics'][arm]=dict(delta_input_cka=cka(sr,I),delta_feature_cka=cka(sr,P),
                transformed_code_delta_feature_cka=cka(sr@L,P),mean_delta_feature_norm=float(np.mean(np.linalg.norm(P,axis=1))),
                actual_input_changed=sum(hasharray(x)!=hasharray(y)for x,y in zip(X,sx)),
                raw_scores_changed=sum(x['score_hash']!=y['score_hash']for x,y in zip(stock,ret)),
                code_gram_error_vs_source=float(np.max(abs(gram(sr@L)-gram(sr)))),
                norm_error=max((abs(x['raw_norm']-x['presented_norm'])for x in admitted),default=0.),
                angle_error=max((abs(x['cos']-float(np.sqrt(1-GAIN**2)))for x in admitted),default=0.),admitted=len(admitted))
        req(all(v['norm_error']<1e-9 and v['angle_error']<1e-9 for v in d['delta_metrics'].values()),'actual matched norm/angle')
        d['matched_held_code_gram_error']=dict(balanced=float(np.max(abs(gram(sr@lifts['balanced'])-gram(sr@lifts['balanced_sham'])))),
            inverse=float(np.max(abs(gram(sr@lifts['inverse'])-gram(sr@lifts['inverse_sham'])))))
        req(max(d['matched_held_code_gram_error'].values())<1e-9,'held matched source-code Gram')
        m=d['delta_metrics'];vs=d['validation']
        for k in ('balanced','inverse'):
            controls=('random','max_sensitive',k+'_sham') if k=='balanced'else ('random','max_sensitive','balanced','inverse_sham')
            primary=m[k]['delta_feature_cka']
            valid=primary is not None and all(m[c]['delta_feature_cka'] is not None and primary>=m[c]['delta_feature_cka']+MARGIN
                and vs[k]['summary']['actual_events']>=vs[c]['summary']['actual_events'] for c in controls)
            absolute=vs[k]['summary']['cka_source_native'];reference=vs['random']['summary']['cka_source_native']
            guard=absolute is not None and reference is not None and absolute>=reference-ABS_TOL
            d.setdefault('qualification',{})[k]=dict(pass_gate=bool(valid and guard),controls=controls,
                predeclared='delta feature CKA +.02 over each control, event availability >= controls, absolute CKA no worse than random-.02')
        req(data_sha256(core.export_runtime_state())==pin and hasharray(core.spiking_language_loop.w_projector.detach().float().cpu().numpy())==W,
            'exact fixed-W owner rollback')
        req(provider.report()['selector_frozen_during_held'],'selector mutation')
        d.update(status='complete',restored_exact=True,physical_ticks=sum(a['summary']['actual_ticks']for a in d['validation'].values()));save()
    except BaseException as e:
        d.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
    return d

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    run(a.seed,a.assets,a.calibration,a.out)
