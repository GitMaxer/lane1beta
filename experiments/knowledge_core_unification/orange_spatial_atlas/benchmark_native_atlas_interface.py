"""A47 disposable stock Flat at the actual post-context/temporal input boundary.

C is independent from the receiver. Source-only HAPT observations define C;
a bounded experimental adapter supplies a distinct residual AFTER stock
language context (including available CA3), never as replacement or token
logits. Full vocab, fixed query, equal realized norm, strict rollback.
This is a geometry-to-physics experiment, not a learned language answer.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.stats import spearmanr
import torch
from .benchmark_hapt_atlas import load,descriptor,pairs,rawdist,PHRASES,HAPT_SHA
from .retentive_weights import calibrate_retentive
from .geometry import make_geometry
from .atlas_envelope import AtlasEnvelope,validate_current
from ..orange_morphogenesis.benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from ..orange_morphogenesis.materialize_native_candidate import runtime_digest
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.harmonic_native_probe import physical_decision
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def digest(x):
    return sha256(np.asarray(x).tobytes()).hexdigest()

def rho(x,y):
    i,j=np.triu_indices(len(x),1)
    a=np.linalg.norm(x[i]-x[j],axis=-1);b=np.linalg.norm(y[i]-y[j],axis=-1)
    if np.ptp(a)<1e-12 or np.ptp(b)<1e-12:return None
    r=spearmanr(a,b).statistic
    return float(r) if np.isfinite(r) else None

def run(seed,assets,events,users):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    records=[(u,a,*descriptor(events[u,a]))for u in users for a in PHRASES]
    user=np.array([r[0]for r in records]);X=np.stack([r[2]for r in records]);Y=np.stack([r[3]for r in records])
    p=rng.permutation(users);fit,cal,held=[np.flatnonzero(np.isin(user,z))for z in (p[:12],p[12:19],p[19:])]
    # One held event per independently held participant selected by fixed RNG,
    # never by its annotation/physical outcome. All modes use the same event.
    h=np.array([rng.choice(held[user[held]==u])for u in p[19:27]])
    f,c=[pairs(z,user,rng)for z in (fit,cal)]
    scale=float(np.median(rawdist(Y[f[0]],Y[f[1]])))
    def obs(z):return np.exp(-rawdist(Y[z[0]],Y[z[1]])/scale)
    g=make_geometry(seed+10000,'local')
    w,info=calibrate_retentive(g,X[f[0]],X[f[1]],obs(f),X[c[0]],X[c[1]],obs(c),packed=True,repaired=True)
    uniform=g.encode(X);weighted=w.encode(X);flat=np.pad(np.c_[X[:,:4],np.cos(X[:,4]),np.sin(X[:,4])],((0,0),(0,58)))
    dense=make_geometry(seed+10000,'dense').encode(X)
    Q=np.linalg.qr(rng.normal(size=(64,64)))[0]
    def adapter(v):return unit((v[h]-v[fit].mean(0))@Q)
    fields=dict(weighted=adapter(weighted),uniform=adapter(uniform),dense=adapter(dense),flat=adapter(flat))
    # Non-geometric matched dose negative, independently mapped to real source.
    fields['source_sham']=unit(rng.normal(size=(len(h),64)))
    # Source geometry retains independent pinned identity and chart; a
    # receiver adapter is separately determined, not encoded into C.
    views=[]
    for ix in h:
        u,a=records[ix][:2];e=events[u,a];src=sha256((e['source']+HAPT_SHA).encode()+b''.join(e[k].tobytes()for k in ('before','motion','after'))).hexdigest()
        v=AtlasEnvelope(scope='HAPT',context='motion',identity=e['source'],epoch=0,source_pin=src,chart_pin=w.id,base_chart_pin=g.id,topology_pin=HAPT_SHA,kind='weighted_point',state='derived_geometry',factors=(64,),values=weighted[ix])
        assert AtlasEnvelope.parse(v.wire()).wire()==v.wire()
        validate_current(v,scope='HAPT',context='motion',identity=e['source'],epoch=0,source_pin=src,chart_pin=w.id)
        views.append(v)
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)))
        core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
        core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
        vocab=tuple(core.spiking_language_loop.token_ids);assert len(vocab)==50257 and set(vocab)==set(range(50257)), (len(vocab),len(set(vocab)))
        warm=0
        for word in ('standing','turn slowly','observe','move forward','stay still','walking','remember','stand upright'):
            cue=core.compute_stimulus_vec64(core.encode_text(word))
            for _ in range(8):
                out=core._single_tick_cortical_step(cue,hippocampal_learning_override=False)
                warm+=int(out.zone_spikes.sum())
        q=core.compute_stimulus_vec64(core.encode_text('observe movement'))
        root=capture_native_checkpoint(core);tick=root.tick
        with core.evaluation_context(strict_content=True):
            comp,out,_,ids=core._language_token_components(q,[],0,cortical_learning=False,hippocampal_learning=False,include_auxiliary_heads=False,output_token_ids=list(vocab))
            raw=out.presented_input.detach().clone().reshape(64)
            native_context=dict(core._last_mesh_context)
            capture_ticks=int(core.chemistry.tick)-tick
        assert capture_native_checkpoint(core)==root
        assert torch.isfinite(raw).all() and raw.norm()>0
        duration=int(core.life.cfg.ticks_per_token);dose=.25*float(raw.norm())
        print('owner',seed,'capture',capture_ticks,'duration',duration,'warm_spikes',warm,'dose',dose,flush=True)
        def trial(sent):
            anchor=capture_native_checkpoint(core);assert anchor==root
            with core.evaluation_context(strict_content=True):
                score,frames=physical_decision(core,core.spiking_language_loop,core.life,sent,vocab,tick,duration,True)
                branch=np.concatenate([c.dendrite.branch_v.detach().cpu().double().numpy().ravel().copy()for c in core.moe_cortex.columns])
                result=dict(scores=score.reshape(-1).copy(),mesh=np.concatenate([f.activity for f in frames]),spikes=np.concatenate([f.zone_spikes for f in frames]).astype(float),branch=branch)
            assert capture_native_checkpoint(core)==root
            return result
        base=trial(raw);again=trial(raw);assert all(np.array_equal(base[k],again[k])for k in base)
        results={};trials=2
        for name,points in fields.items():
            res=[];norms=[];changed=0
            for point in points:
                sent=raw+torch.as_tensor(point*dose,dtype=raw.dtype,device=raw.device)
                actual=float((sent-raw).double().norm());assert abs(actual-dose)<max(1e-6,dose*1e-5)
                r=trial(sent);res.append(r);norms.append(actual);trials+=1
                changed+=int(not np.array_equal(r['spikes'],base['spikes']))
            summary={k:dict(delta_mean=float(np.mean([np.linalg.norm(r[k]-base[k])for r in res])),source_distance_rho=rho(np.stack([r[k]for r in res]),Y[h]),input_distance_rho=rho(np.stack([r[k]for r in res]),points))for k in base}
            results[name]=dict(metrics=summary,geometry_distance_rho=rho(points,Y[h]),spike_count_trace_changed=changed,norm_min=min(norms),norm_max=max(norms))
            print(seed,name,results[name],flush=True)
        return dict(seed=seed,fit_participants=12,cal_participants=7,held_participants=len(h),warm_ticks=64,warm_spikes=warm,stock_context_ticks=capture_ticks,stock_ca3_status=native_context.get('ca3_trace_status'),stock_ca3_norm=native_context.get('ca3_norm'),stock_input_sha=digest(raw.detach().cpu().numpy()),anchor=root.state['runtime_sha256'],source_wires=[sha256(v.wire()).hexdigest()for v in views],armed_ticks=trials*duration,vocabulary=len(vocab),equal_dose=dose,baseline_replay_exact=True,all_rollback_exact=True,metrics=results)
    finally:core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[10801,10802,10803]);a=p.parse_args()
    assets=a.assets.resolve();verify(assets/'data/gpt2/vocab.json',VOCAB_SHA);verify(assets/'data/gpt2/merges.txt',MERGES_SHA);torch.set_num_threads(1)
    events,users=load(assets/'hapt/uci341.zip');panels=[]
    for seed in a.seeds:
        r=run(seed,assets,events,users);panels.append(r)
        obj=dict(scope='actual stock post-context temporal input residual, fixed raw query and strict rollback; no deployed adapter, no semantic/language claim',runtime=list(runtime_digest(Path.cwd())),archive=HAPT_SHA,panels=panels,complete=len(panels)==len(a.seeds))
        t=a.out.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');t.replace(a.out)
