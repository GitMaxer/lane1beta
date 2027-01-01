"""A61 stock HMT14 native active CA3, independent HAPT C and FIT adapter.
No sidecar in runtime, no logits injection. Actual trained category prompt
cues are receiver-supervision only on FIT/CAL subjects; HELD read fixed
generic prompt plus equal bounded post-context residual from observed sensor.
One native first-token decision, not a free generated semantic answer.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from .benchmark_hapt_atlas import load,descriptor,pairs,rawdist,PHRASES,HAPT_SHA
from .benchmark_native_atlas_interface import unit,digest,rho
from .retentive_weights import calibrate_retentive
from .geometry import make_geometry
from .atlas_envelope import AtlasEnvelope,validate_current
from ..orange_morphogenesis.benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from ..orange_morphogenesis.materialize_native_candidate import runtime_digest
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.harmonic_native_probe import physical_decision
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.app.data import TokenizedDialogPair

RUNTIME=('c552b51f72cddeea9dc138a78330bb80e9d08592b31a163bc1280a269c83d743',255)
GENERIC='summarize the sensor record'
DEST={7:'sitting',8:'standing',9:'lying',10:'sitting',11:'lying',12:'standing'}
def specific(a):return 'recorded movement '+PHRASES[a]
def context(core,q,vocab):
    comp,out,_,_=core._language_token_components(q,[],0,cortical_learning=False,hippocampal_learning=False,include_auxiliary_heads=False,output_token_ids=list(vocab))
    raw=out.presented_input.detach().clone().reshape(64);m=core._last_mesh_context
    return raw,{k:m.get(k)for k in ('ca3_norm','ca3_resonance','ca3_match_resonance','ca3_trace_status','ca3_pole_idx','ca3_cue_available','ca3_swr_status')}
def prepare(core,prompt):
    raw=core.compute_stimulus_vec64(core.encode_text(prompt))
    q,poles,_=core._prepare_language_query(prompt,raw,use_ngrams=False,fast=True,hippocampal_learning_override=False)
    return core._decoder_query(q,poles),len(poles)
def adapter(F,Y,C,T,fit,cal,held,rng,sham=False):
    a=F[fit];b=Y[fit];mu=a.mean(0);mv=b.mean(0)
    X=a-mu;B=b-mv
    if sham:B=B[rng.permutation(len(B))]
    candidates=[]
    for l in (.001,.01,.1,1.,10.):
        w=np.linalg.solve(X.T@X+l*np.eye(X.shape[1]),X.T@B)
        pred=(F[cal]-mu)@w+mv
        err=float(np.mean((pred-Y[cal])**2));candidates.append((err,l,w))
    err,l,w=min(candidates,key=lambda a:a[0])
    h=(F[held]-mu)@w+mv
    return unit(h),dict(lambda_=l,cal_mse=err,held_cue_mse=float(np.mean((h-Y[held])**2)),matrix_bytes=w.nbytes+mu.nbytes+mv.nbytes)
def run(seed,assets,events,users):
    assert runtime_digest(Path.cwd())==RUNTIME
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    records=[(u,a,*descriptor(events[u,a]))for u in users for a in PHRASES]
    user=np.array([r[0]for r in records]);X=np.stack([r[2]for r in records]);Y=np.stack([r[3]for r in records])
    p=rng.permutation(users);fit,cal,held=[np.flatnonzero(np.isin(user,z))for z in (p[:12],p[12:19],p[19:])]
    h=np.array([rng.choice(held[user[held]==u])for u in p[19:27]])
    f,c=[pairs(z,user,rng)for z in (fit,cal)];scale=float(np.median(rawdist(Y[f[0]],Y[f[1]])))
    def obs(z):return np.exp(-rawdist(Y[z[0]],Y[z[1]])/scale)
    g=make_geometry(seed+10000,'local');w,_=calibrate_retentive(g,X[f[0]],X[f[1]],obs(f),X[c[0]],X[c[1]],obs(c),packed=True,repaired=True)
    uniform=g.encode(X);weighted=w.encode(X);dense=make_geometry(seed+10000,'dense').encode(X);flat=np.pad(np.c_[X[:,:4],np.cos(X[:,4]),np.sin(X[:,4])],((0,0),(0,58)))
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=IntegrationConfig(language_full_window=True),cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        # The 6 source annotation categories are present in FIT only. No
        # CAL/HELD participant signal or target is sent into native training.
        assert set(records[i][1]for i in fit)==set(PHRASES)
        lessons=[(GENERIC,'motion')]+[(specific(a),DEST[a])for a in PHRASES]
        core.spiking_language_loop.ensure_tokens(list(range(50257)));vocab=tuple(core.spiking_language_loop.token_ids);assert vocab==tuple(range(50257))
        core.configure_online_learning(enabled=False)
        dest_tokens={a:core.encode_text(DEST[a])for a in DEST};assert all(len(x)>0 for x in dest_tokens.values())
        start=int(core.chemistry.tick)
        for wave in range(3):
            order=list(rng.permutation(len(lessons)))+list(rng.permutation(len(lessons)))
            train=[TokenizedDialogPair('HAPT FIT observed transition label',core.encode_text(lessons[i][0]),core.encode_text(lessons[i][1]))for i in order]
            report=core.train_wave_with_neuromodulator_reward(train,wave_idx=wave+1,training_modules=('spiking','hippocampus','dendritic','onset'))
            print('wave',seed,wave+1,int(core.chemistry.tick)-start,'episodes',report.get('hippocampal_episodes_trained'),flush=True)
        training_ticks=int(core.chemistry.tick)-start
        core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
        core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
        owner=capture_native_checkpoint(core);capture_ticks=0
        # Independently observe the trained native recipient's contextual
        # cue for each source-label lesson, no physical intervention here.
        capture={};meta={}
        for prompt,_ in lessons:
            with core.evaluation_context(strict_content=True):
                q,npoles=prepare(core,prompt);raw,s=context(core,q,vocab);ticks=int(core.chemistry.tick)-owner.tick
                capture[prompt]=raw.detach().cpu().double().numpy().copy();meta[prompt]=dict(poles=npoles,**s);capture_ticks+=ticks
            assert capture_native_checkpoint(core)==owner
        print('contexts',seed,meta,flush=True)
        if not (meta[GENERIC]['ca3_norm']>0 and meta[GENERIC]['ca3_trace_status']=='unique' and meta[GENERIC]['ca3_cue_available']):
            return dict(seed=seed,status='active_ca3_not_qualified',training_ticks=training_ticks,capture_ticks=capture_ticks,contexts=meta,rollback_exact=True)
        base_capture=capture[GENERIC]
        R=np.stack([capture[specific(a)]-base_capture for _,a,_,_ in records])
        # Fresh observed source envelope remains independent of native adapter.
        views=[]
        for ix in h:
            u,a=records[ix][:2];e=events[u,a];src=sha256((e['source']+HAPT_SHA).encode()+b''.join(e[k].tobytes()for k in ('before','motion','after'))).hexdigest()
            v=AtlasEnvelope(scope='HAPT',context='motion',identity=e['source'],epoch=0,source_pin=src,chart_pin=w.id,base_chart_pin=g.id,topology_pin=HAPT_SHA,kind='weighted_point',state='derived_geometry',factors=(64,),values=weighted[ix])
            assert AtlasEnvelope.parse(v.wire()).wire()==v.wire();validate_current(v,scope='HAPT',context='motion',identity=e['source'],epoch=0,source_pin=src,chart_pin=w.id)
            views.append(sha256(v.wire()).hexdigest())
        fields={};adapter_info={}
        for name,F in [('weighted',weighted),('uniform',uniform),('dense',dense),('flat',flat),('source_sham',weighted)]:
            fields[name],adapter_info[name]=adapter(F,R,None,None,fit,cal,h,rng,sham=name=='source_sham')
        # Run the same stock query preparation once, then freeze the real
        # post-query state. Capture stock cue from that exact state and roll
        # back its trial; every subsequent physical arm uses that state.
        q,npoles=prepare(core,GENERIC);root=capture_native_checkpoint(core);prep_ticks=root.tick-owner.tick
        with core.evaluation_context(strict_content=True):
            raw,actual=context(core,q,vocab);stock_ticks=int(core.chemistry.tick)-root.tick
        assert capture_native_checkpoint(core)==root
        assert actual['ca3_norm']>0 and actual['ca3_trace_status']=='unique'
        assert np.array_equal(raw.detach().cpu().double().numpy(),base_capture)
        duration=int(core.life.cfg.ticks_per_token);dose=.25*float(raw.norm())
        def trial(sent):
            assert capture_native_checkpoint(core)==root
            with core.evaluation_context(strict_content=True):
                scores,frames=physical_decision(core,core.spiking_language_loop,core.life,sent,vocab,root.tick,duration,True)
                branch=np.concatenate([c.dendrite.branch_v.detach().cpu().double().numpy().ravel().copy()for c in core.moe_cortex.columns])
                result=dict(scores=scores.reshape(-1).copy(),mesh=np.concatenate([f.activity for f in frames]),spikes=np.concatenate([f.zone_spikes for f in frames]).astype(float),branch=branch)
            assert capture_native_checkpoint(core)==root
            return result
        base=trial(raw);again=trial(raw);assert all(np.array_equal(base[k],again[k])for k in base)
        target=np.asarray([dest_tokens[records[i][1]][0]for i in h],int)
        columns={tid:j for j,tid in enumerate(vocab)};target_col=np.array([columns[t]for t in target])
        def score(res):
            s=np.stack([r['scores']for r in res]);y=s[np.arange(len(s)),target_col]
            pred=s.argmax(1);copy=s.copy();copy[np.arange(len(s)),target_col]=-np.inf
            return dict(first_token_exact=int((pred==target_col).sum()),mean_target_margin=float(np.mean(y-copy.max(1))),
                        target_rank_median=float(np.median(np.sum(s>y[:,None],axis=1)+1)),
                        source_score_rho=rho(s,Y[h]),source_mesh_rho=rho(np.stack([r['mesh']for r in res]),Y[h]),source_branch_rho=rho(np.stack([r['branch']for r in res]),Y[h]))
        results={'base':score([base]*len(h))};trials=2
        for name,points in fields.items():
            res=[];norms=[]
            for point in points:
                if np.linalg.norm(point)<.99:raise ValueError('zero adapter field')
                sent=raw+torch.as_tensor(point*dose,dtype=raw.dtype,device=raw.device)
                actual_dose=float((sent-raw).double().norm());assert abs(actual_dose-dose)<max(1e-6,dose*1e-5)
                res.append(trial(sent));norms.append(actual_dose);trials+=1
            results[name]=dict(**score(res),spike_count_changed=sum(not np.array_equal(r['spikes'],base['spikes'])for r in res),norm_min=min(norms),norm_max=max(norms))
            print('arm',seed,name,results[name],flush=True)
        return dict(seed=seed,status='complete',training_ticks=training_ticks,capture_ticks=capture_ticks,prep_ticks=prep_ticks,stock_capture_ticks=stock_ticks,decision_ticks=trials*duration,
            contexts=meta,active_context=actual,freeze_hash=root.state['runtime_sha256'],fixed_input_sha=digest(raw.detach().cpu().numpy()),source_wires=views,full_vocab=len(vocab),held=len(h),
            target_first_token_ids=target.tolist(),destination_tokens=dest_tokens,adapter_info=adapter_info,equal_dose=dose,baseline_replay_exact=True,all_rollback_exact=True,results=results)
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[11901,11902,11903]);a=p.parse_args()
    assets=a.assets.resolve();verify(assets/'data/gpt2/vocab.json',VOCAB_SHA);verify(assets/'data/gpt2/merges.txt',MERGES_SHA);torch.set_num_threads(1)
    events,users=load(assets/'hapt/uci341.zip');panels=[]
    for seed in a.seeds:
        r=run(seed,assets,events,users);panels.append(r);obj=dict(scope='trained stock active CA3; observed HAPT geometry, CAL receiver adapter; same generic raw query, bounded post-context physical input; no deployment or free language claim',runtime=list(RUNTIME),archive=HAPT_SHA,panels=panels,complete=len(panels)==len(a.seeds))
        t=a.out.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');t.replace(a.out)
