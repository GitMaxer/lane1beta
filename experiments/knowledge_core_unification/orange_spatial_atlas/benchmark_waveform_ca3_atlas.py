"""A87 fresh source waveform geometry and native acquired receiver test.

Same A61 observed FIT lessons and source C/receiver regression; actual
stock free-generation tests on acquired lessons, then separately CAL
common spherical dose selected with native physical decision evidence.
Fixed generic post-query anchor, identical angle/norm across geometries.
No token injection or deployment. HELD first-token outcome only.
"""
import argparse,json,random
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from .benchmark_active_ca3_atlas import RUNTIME,GENERIC,DEST,specific,prepare,context,adapter
from .benchmark_hapt_atlas import load,descriptor,pairs,rawdist,PHRASES,HAPT_SHA
from .geometry import make_geometry
from .retentive_weights import calibrate_retentive
from .benchmark_native_atlas_interface import unit,digest
from ..orange_morphogenesis.benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from ..orange_morphogenesis.materialize_native_candidate import runtime_digest
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.harmonic_native_probe import physical_decision
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe

def geodesic(raw,point,angle):
    # Tangent projection separates source direction from base amplitude.
    # This is an experimental new vector on the input sphere, not a token
    # prediction or direct injection of output logits.
    x=raw.detach().double();length=x.norm();u=x/length
    p=torch.as_tensor(point,dtype=torch.float64,device=x.device);v=p-(p@u)*u
    if not torch.isfinite(v).all()or float(v.norm())<1e-8:raise ValueError('degenerate tangent residual')
    t=(torch.cos(torch.tensor(angle,dtype=torch.float64))*u+torch.sin(torch.tensor(angle,dtype=torch.float64))*v/v.norm())*length
    t=t.to(raw);actual=float(torch.acos(torch.clamp((t.double()@u)/t.double().norm(),-1,1)))
    assert abs(float(t.double().norm()-length))<1e-6 and abs(actual-angle)<1e-5
    return t,actual
def source_geometry(Y,fit,cal,f,c,rng):
    # Same 32 observed physical PCA coordinates for all numerical arms.
    # PCA and scaling use FIT only; frequency selection uses measured
    # raw-waveform similarity CAL (not source category/native output).
    mu=Y[fit].mean(0);_,_,V=np.linalg.svd(Y[fit]-mu,full_matrices=False)
    A=(Y-mu)@V[:32].T;sd=np.maximum(A[fit].std(0),1e-8)
    X=np.tanh(.5*A/sd)
    W=rng.normal(size=(32,32))/np.sqrt(32)
    scale=float(np.median(rawdist(Y[f[0]],Y[f[1]])))
    target=np.exp(-rawdist(Y[c[0]],Y[c[1]])/scale)
    info={}
    def harmonic(Z,name):
        opts=[]
        for rate in (.25,.5,1.,1.5,2.,4.) if name=='dense' else (.25,.5,1.,1.5):
            phi=rate*Z
            C=np.stack((np.cos(phi),np.sin(phi)),axis=-1).reshape(len(Z),64)/np.sqrt(32)
            sim=np.sum(C[c[0]]*C[c[1]],axis=1)
            err=float(np.sqrt(np.mean((sim-target)**2)));opts.append((err,rate,C))
        err,rate,C=min(opts,key=lambda x:(x[0],x[1]));info[name]=dict(cal_kernel_rmse=err,rate=rate)
        return C
    local=harmonic(X,'local');dense=harmonic(X@W,'dense')
    s=float(np.median(rawdist(X[f[0]],X[f[1]])))
    flat=np.pad(X,((0,0),(0,32)))
    sim=np.exp(-rawdist(X[c[0]],X[c[1]])/max(s,1e-12))
    info['flat']=dict(cal_kernel_rmse=float(np.sqrt(np.mean((sim-target)**2))))
    return local,dense,flat,info
def run(seed,assets,events,users,mode="stock"):
    assert runtime_digest(Path.cwd())==RUNTIME
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    records=[(u,a,*descriptor(events[u,a]))for u in users for a in PHRASES]
    user=np.array([r[0]for r in records]);X=np.stack([r[2]for r in records]);Y=np.stack([r[3]for r in records])
    p=rng.permutation(users);fit,cal,held=[np.flatnonzero(np.isin(user,z))for z in (p[:12],p[12:19],p[19:])]
    h=np.array([rng.choice(held[user[held]==u])for u in p[19:27]])
    f,c=[pairs(z,user,rng)for z in (fit,cal)]
    local,dense,flat,source_info=source_geometry(Y,fit,cal,f,c,np.random.default_rng(seed+70000))
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=IntegrationConfig(language_full_window=True),cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    receipts=[]
    if mode=="stock":scope=nullcontext()
    elif mode=="phase_split":
        from ..blue_wave17_phase_isolation.projection import scoped
        scope=scoped(mode,seed+291,receipts)
    else:raise ValueError("known detached phase receiver")
    try:
      with scope:
        lessons=[(GENERIC,'motion')]+[(specific(a),DEST[a])for a in PHRASES]
        core.spiking_language_loop.ensure_tokens(list(range(50257)));vocab=tuple(core.spiking_language_loop.token_ids);assert vocab==tuple(range(50257))
        core.configure_online_learning(enabled=False);targets={a:core.encode_text(DEST[a])[0]for a in DEST}
        start=int(core.chemistry.tick)
        for wave in range(3):
            order=list(rng.permutation(len(lessons)))+list(rng.permutation(len(lessons)))
            train=[TokenizedDialogPair('HAPT FIT observed transition label',core.encode_text(lessons[i][0]),core.encode_text(lessons[i][1]))for i in order]
            report=core.train_wave_with_neuromodulator_reward(train,wave_idx=wave+1,training_modules=('spiking','hippocampus','dendritic','onset'))
            print('wave',seed,wave+1,int(core.chemistry.tick)-start,flush=True)
        training_ticks=int(core.chemistry.tick)-start
        core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
        core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
        owner=capture_native_checkpoint(core)
        cases=[GenerationCase('generic','stock_acquisition',GENERIC,('motion',))]+[GenerationCase(str(a),'stock_acquisition',specific(a),(DEST[a],))for a in PHRASES]
        acquired=run_native_generation_probe(core,cases,max_tokens=4,max_physical_ticks=4000,max_seconds=420.,release_adaptation=False)
        assert capture_native_checkpoint(core)==owner
        get={r['case_id']:r for r in acquired['rows']};qualified=[a for a in PHRASES if get[str(a)]['completed_correct']and get[str(a)]['native_surface_verified']]
        print('acquired',seed,qualified,[(r['case_id'],r['observed_output'],r['finish_reason'])for r in acquired['rows']],flush=True)
        if len(qualified)<2:
            return dict(seed=seed,mode=mode,status='acquisition_gate_refused',training_ticks=training_ticks,acquisition=acquired,qualified_categories=qualified,rollback=True)
        capture={};meta={};capture_ticks=0
        for prompt,_ in lessons:
            with core.evaluation_context(strict_content=True):
                q,npoles=prepare(core,prompt);raw,s=context(core,q,vocab);ticks=int(core.chemistry.tick)-owner.tick
                capture[prompt]=raw.detach().cpu().double().numpy().copy();meta[prompt]=dict(poles=npoles,**s);capture_ticks+=ticks
            assert capture_native_checkpoint(core)==owner
        if not (meta[GENERIC]['ca3_norm']>0 and meta[GENERIC]['ca3_trace_status']=='unique'):
            return dict(seed=seed,mode=mode,status='active_ca3_refused',training_ticks=training_ticks,acquisition=acquired,qualified_categories=qualified,contexts=meta,rollback=True)
        R=np.stack([capture[specific(a)]-capture[GENERIC]for _,a,_,_ in records])
        # Exact preplanned CAL observed participants: one transition each,
        # categories span six source annotations. No HELD outcome.
        j=np.array([next(i for i in cal if records[i][0]==u and records[i][1]==a)for u,a in zip(p[12:18],sorted(PHRASES))])
        allidx=np.r_[j,h];fields={};info={}
        for name,F in [('local',local),('dense',dense),('flat',flat),('source_sham',local)]:
            fields[name],info[name]=adapter(F,R,None,None,fit,cal,allidx,rng,sham=name=='source_sham')
        q,poles=prepare(core,GENERIC);root=capture_native_checkpoint(core)
        with core.evaluation_context(strict_content=True):raw,m=context(core,q,vocab)
        assert capture_native_checkpoint(core)==root and m['ca3_norm']>0 and m['ca3_trace_status']=='unique'
        assert np.array_equal(raw.detach().cpu().double().numpy(),capture[GENERIC])
        duration=int(core.life.cfg.ticks_per_token);trials=0
        def trial(sent):
            nonlocal trials
            assert capture_native_checkpoint(core)==root
            with core.evaluation_context(strict_content=True):
                scores,frames=physical_decision(core,core.spiking_language_loop,core.life,sent,vocab,root.tick,duration,True)
                sp=np.concatenate([f.zone_spikes for f in frames]).astype(float)
            assert capture_native_checkpoint(core)==root;trials+=1;return scores.reshape(-1).copy(),sp
        stock,sp=trial(raw);s2,sp2=trial(raw);assert np.array_equal(stock,s2)and np.array_equal(sp,sp2)
        def summary(s,ii):
            S=np.stack(s);y=np.array([targets[records[i][1]]for i in ii]);# ordered vocabulary is range 50257
            own=S[np.arange(len(y)),y];copy=S.copy();copy[np.arange(len(y)),y]=-np.inf
            return dict(exact=int((S.argmax(1)==y).sum()),margin=float(np.mean(own-copy.max(1))),mean_rank=float(np.mean(np.sum(S>own[:,None],axis=1)+1)),
                        qualified_categories_exact=int(np.sum((S.argmax(1)==y)&np.array([records[i][1]in qualified for i in ii]))),qualified_categories_n=sum(records[i][1]in qualified for i in ii))
        # Equal dose across all arms; predeclared common CAL objective
        # average first-token margin, not arm-specific HELD choice.
        cal_stats={};opts=[]
        for angle in (0.,.55,.95):
            out={}
            for name,A in fields.items():
                scores=[]
                for point in A[:len(j)]:
                    if angle==0.:s=stock
                    else:sent,_=geodesic(raw,point,angle);s,_=trial(sent)
                    scores.append(s)
                out[name]=summary(scores,j)
            cal_stats[str(angle)]=out;opts.append((np.mean([r['margin']for r in out.values()]),-angle,angle))
            print('CAL',seed,angle,out,flush=True)
        chosen=max(opts)[2];out={'base':summary([stock]*len(h),h)}
        for name,A in fields.items():
            scores=[];changed=0
            for point in A[len(j):]:
                if chosen==0.:s,v=stock,sp
                else:sent,_=geodesic(raw,point,chosen);s,v=trial(sent)
                scores.append(s);changed+=int(not np.array_equal(v,sp))
            out[name]=dict(**summary(scores,h),spike_count_changed=changed)
        print('HELD',seed,chosen,out,flush=True)
        return dict(seed=seed,mode=mode,status='complete',training_ticks=training_ticks,acquisition=acquired,qualified_categories=qualified,contexts=meta,active_context=m,
                    capture_ticks=capture_ticks,decision_ticks=trials*duration,cal_count=len(j),held_count=len(h),angle=chosen,cal_stats=cal_stats,held=out,adapter_info=info,source_geometry=source_info,baseline_replay_exact=True,all_rollback_exact=True,full_vocab=len(vocab),phase_receipts=len(receipts))
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[13901,13902,13903]);p.add_argument('--mode',choices=('stock','phase_split'),default='phase_split');a=p.parse_args()
    assets=a.assets.resolve();verify(assets/'data/gpt2/vocab.json',VOCAB_SHA);verify(assets/'data/gpt2/merges.txt',MERGES_SHA);torch.set_num_threads(1)
    events,users=load(assets/'hapt/uci341.zip');panels=[]
    for seed in a.seeds:
        r=run(seed,assets,events,users,a.mode);panels.append(r);obj=dict(mode=a.mode,scope='actual full-waveform FIT PCA32 local/dense harmonic vs flat same observed coordinates, native phase_split acquisition gate and common CAL equal angular dose, held first-token only; no runtime edit',runtime=list(RUNTIME),archive=HAPT_SHA,panels=panels,complete=len(panels)==len(a.seeds))
        t=a.out.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');t.replace(a.out)
