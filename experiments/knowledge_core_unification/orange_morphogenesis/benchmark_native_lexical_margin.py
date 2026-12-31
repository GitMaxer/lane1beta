"""M327 passive native threshold-margin and refractory diagnostics.
Actual current lexical composition, independent endpoint-hash, wrong source
and zero fields with fixed stock cue, Θ and warm root. Capture native
pre-reset voltage/effective threshold, availability, down-phase and actual
emitted event. Offline comparator offset counts only, explicitly NOT new
physical trajectories or a threshold intervention.
"""
import argparse,json,random
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .benchmark_oewn_relation_composition import oracle
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import WIKI_SHA,WIKI_URL
from .lexical_path_field import LexicalPathField
from .native_margin_capture import capture_margins
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,data):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;a,key,keys,input_pin=prepare(core,seed,data,transactional_index=True);f=LexicalPathField(a);lp=a.lexical.pin();pp=a.paths.pin();roles=('hypernym','hypernym');rng=np.random.default_rng(seed+327001);groups=defaultdict(list)
    for i,ss in membership.items():
        if len(ss)!=1:continue
        sid=next(iter(ss));p,un=oracle(graph,sid,roles)
        if not un and len(p)==1:groups[p[0][-1]].append((i,p[0]))
    pool=list(rng.permutation(sorted(g for g,v in groups.items() if len({p[1] for i,p in v})>=2)));pairs=[]
    for g in pool[:200]:
        cand=[]
        for ix in rng.permutation(len(groups[g]))[:24]:
            i,path=groups[g][ix];cue=key(vocab[i]);x=f.read(cue,(),roles,expected_lexical=lp,expected_paths=pp,kind='composed');e=f.read(cue,(),roles,expected_lexical=lp,expected_paths=pp,kind='endpoint')
            if x is None or e is None or not x.query.paths[0][-1].paths:continue
            assert x.query.paths[0][-1].paths==(path,) and f.verify(x,cue,(),expected_lexical=lp,expected_paths=pp) and f.verify(e,cue,(),expected_lexical=lp,expected_paths=pp)
            if cand and (path[0]==cand[0]['path'][0] or path[1]==cand[0]['path'][1]):continue
            cand.append(dict(cue=cue,composed=x,endpoint=e,path=path))
            if len(cand)==2:break
        if len(cand)==2:pairs.append(cand)
        if len(pairs)==3:break
    if len(pairs)<3:return dict(seed=seed,qualified=False,reason='fewer than three independent complete paired endpoint groups',groups=len(pairs))
    n=len(pairs);core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False;columns=core.moe_cortex.columns
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+327131+k,gain=1.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in columns];warm=0.
    for word in ('standing','turn slowly','observe','move forward','stay still','walking','remember','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(word))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    fixed=[pin(c.dendrite.w_syn) for c in columns];ticks=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    root=digest();snap=core.export_runtime_state();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest();core.moe_cortex.capture_zone_afferents=True
    def install(field):
        norm=float(np.linalg.norm(field));img=[physical_image(c.dendrite) for c in columns];clock=int(core.chemistry.tick)
        for c in columns:
            x=torch.as_tensor(np.array(field,copy=True),dtype=c.dendrite.rich.dtype,device=c.dendrite.rich.device);c.dendrite.set_rich(x,absent=norm<=1e-12);c.dendrite.gain=1.
        assert all(equal_image(a1,physical_image(c.dendrite)) for a1,c in zip(img,columns));assert fixed==[pin(c.dendrite.w_syn) for c in columns] and int(core.chemistry.tick)==clock
    def collect(cue,n1):
        nonlocal ticks
        sp=[];me=[];vol=[];act=[];tree=[];soma=[];dend=[];margin=[];avail=[];down=[];outsp=[];dose=0.;x=torch.as_tensor(cue,dtype=columns[0].dendrite.w_syn.dtype,device=columns[0].dendrite.w_syn.device)
        for _ in range(n1):
            with capture_margins([c.pyr for c in columns]) as record:
                v=core._single_tick_cortical_step(x,hippocampal_learning_override=False)
            mm=[];av=[];dd=[];ss=[]
            for c in columns:
                mm1,re,down1,ss1=record[id(c.pyr)];mm.append(mm1.cpu().numpy().ravel());av.append((re<=0).cpu().numpy().ravel());dd.append(down1.cpu().numpy().ravel());ss.append(ss1.cpu().numpy().ravel())
            margin.append(np.concatenate(mm));avail.append(np.concatenate(av));down.append(np.concatenate(dd));outsp.append(np.concatenate(ss));sp.append(v.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());me.append(v.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]));ff=v.zone_event_frames[0].zone_afferents[:,0].detach().float().cpu().numpy()
            act.append(np.concatenate([c.dendrite._last_branch_act.detach().float().cpu().numpy().ravel().copy() for c in columns]));gs=[]
            for c in columns:
                d=c.dendrite;linear=(d._last_branch_act*d.alpha.unsqueeze(0)).sum(dim=-1);g=8.*torch.tanh(.18*linear+.025*linear.square()) if d.enable_deep_7level else linear.clamp(0.,8.);gs.append(g.detach().float().cpu().numpy().ravel().copy())
            tree.append(np.concatenate(gs));soma.append(np.concatenate([c.pyr.v_s.detach().float().cpu().numpy().ravel().copy() for c in columns]));dend.append(np.concatenate([c.pyr.v_d.detach().float().cpu().numpy().ravel().copy() for c in columns]))
            for k,c in enumerate(columns):dose+=(c.dendrite.gain*float(np.linalg.norm(ff[k])))**2*float(c.dendrite.rich.square().sum())
        ticks+=n1;assert fixed==[pin(c.dendrite.w_syn) for c in columns];return tuple(np.stack(t) for t in (sp,me,vol,act,tree,soma,dend,margin,avail,down,outsp)),dose
    def same(a1,b):return all(np.array_equal(x,y) for x,y in zip(a1,b))
    def random_code(k):
        s=int.from_bytes(sha256(str(k).encode()).digest()[:8],'little');return np.random.default_rng(s).choice((-1.,1.),size=256)/16.
    out={m:[] for m in ('composed','endpoint_hash','wrong','zero')};dose={m:[] for m in out};exact=0
    try:
        for j,pair in enumerate(pairs):
            for t,row in enumerate(pair):
                cue=row['cue'];assert f.verify(row['composed'],cue,(),expected_lexical=lp,expected_paths=pp);fields={'composed':row['composed'].field,'endpoint_hash':random_code(('hash',row['path'][-1])),'wrong':pairs[(j+(1 if t else 0))%n][t]['composed'].field,'zero':np.zeros(256)};prefix=None;traj={}
                for name,field in fields.items():
                    restore();p0,_=collect(cue,16)
                    if prefix is None:prefix=p0
                    else:assert same(prefix,p0)
                    install(field);v,d=collect(cue,16);traj[name]=v;out[name].append(v);dose[name].append(d)
                restore();p0,_=collect(cue,16);assert same(prefix,p0);install(fields['composed']);v,d=collect(cue,16);assert same(v,traj['composed']);exact+=1
        def geom(mode,coord):
            q=[(x[coord]-z[coord]).astype(np.float64).ravel() for x,z in zip(out[mode],out['zero'])];ref=q[::2];held=q[1::2];m=np.asarray([[np.mean((x-y)**2) for x in ref] for y in held]);margin=np.min(m+np.eye(n)*1e9,axis=1)-np.diag(m);return dict(strict_top1=int(np.sum(margin>1e-15)),correct_distance=float(np.mean(np.diag(m))),other_distance=float(np.mean(m[~np.eye(n,dtype=bool)])),nearest_margin=float(np.mean(margin)),nonzero=sum(float(np.linalg.norm(x))>1e-12 for x in q),mean_delta_l2=float(np.mean([np.linalg.norm(x) for x in q])))
        stats={};comparisons=[]
        for m,rs in out.items():
            all_m=np.concatenate([x[7].ravel() for x in rs]);av=np.concatenate([x[8].ravel() for x in rs]);down=np.concatenate([x[9].ravel() for x in rs]);sp=np.concatenate([x[10].ravel() for x in rs]);pred=(all_m>0)&av&~down;assert np.array_equal(pred,sp>0);stats[m]=dict(margin=geom(m,7),soma_v=geom(m,5),spikes=geom(m,0),mesh=geom(m,1),available_fraction=float(np.mean(av)),down_fraction=float(np.mean(down)),positive_margin_fraction=float(np.mean(all_m>0)),near_threshold_available={str(w):int(np.sum((abs(all_m)<=w)&av&~down)) for w in (.1,.25,.5,1.)},actual_events=int(np.sum(sp)),mean_dose=float(np.mean(dose[m])))
        for a1,b,z in zip(out['composed'],out['wrong'],out['zero']):
            def comp(t,u):
                mm1,mm2=t[7],u[7];av=t[8]&u[8]&~t[9]&~u[9];delta=abs(mm1-mm2);return dict(actual_changed=int(np.count_nonzero(t[10]!=u[10])),mean_abs_margin_delta=float(delta.mean()),max_abs_margin_delta=float(delta.max()),available_cells=int(av.sum()),available_margin_sign_changed=int(np.count_nonzero((mm1>0)!=(mm2>0))),offset_sweep={str(w):int(np.count_nonzero(((mm1>w)!=(mm2>w))&av)) for w in (-1.,-.5,-.25,-.1,0.,.1,.25,.5,1.)})
            comparisons.append(dict(actual_wrong=comp(a1,b),actual_zero=comp(a1,z)))
        assert input_weights(core)==input_pin;return dict(seed=seed,qualified=True,groups=n,word_queries=2*n,exact_replay=exact,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,metrics=stats,comparisons=comparisons)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);panels=[]
    for seed in (327101,327111,327121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='actual Flat passive pre-reset threshold/refractory margin diagnostic, offline uniform offset sensitivity only, no changed native output',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
