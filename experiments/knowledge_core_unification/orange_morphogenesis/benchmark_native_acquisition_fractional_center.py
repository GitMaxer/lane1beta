"""M334 actual new source acquisition under calibrated fractional tonic
compared to stock. CAL uses independent already-observed lexical source
paths, no target semantic labels. Both configurations separately instantiate
identical initial source inventory and acquire the same withheld real
subject rows, same native initial root. Within each, unchanged cue/Theta
and live no-reset source publication; compare matched wrong/zero and known
same-endpoint reference. Explicit candidate runtime only.
"""
import argparse,json,random
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_oewn_relation_composition import oracle
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import WIKI_SHA,WIKI_URL
from .lexical_path_field import LexicalPathField
from .typed_relation_composition import TypedRelationComposition
from .lexical_path_authority import LexicalPathAuthority
from .fractional_basal_center import fractional_center_context
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,data,held):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;a,key,keys,fixed_input=prepare(core,seed,data,transactional_index=True);f=LexicalPathField(a);lp=a.lexical.pin();p=a.paths.pin();roles=('hypernym','hypernym');rng=np.random.default_rng(seed+334001);known=defaultdict(list);novel=[]
    for i,ss in sorted(membership.items()):
        if len(ss)!=1:continue
        sid=next(iter(ss));path,un=oracle(graph,sid,roles)
        if not un and len(path)==1:known[path[0][-1]].append((i,path[0]))
        ts={t for r,t in graph[sid] if r=='hypernym'}
        if len(ts)==1:
            mid=next(iter(ts));s=held.get(mid)
            if s is not None:
                z={t for r,t in s.edges if r=='hypernym'}
                if len(z)==1:novel.append((i,sid,mid,next(iter(z))))
    pairs=[];used=set();endpoints=set()
    for j in rng.permutation(len(novel)):
        i,sid,mid,end=novel[j]
        if mid in used or end in endpoints or end not in known:continue
        cue=key(vocab[i]);x=a.query(cue,(),roles,expected_lexical=lp,expected_paths=p)
        if x is None or x.lexical.membership_receipt is None or x.status!='unresolved-path' or f.read(cue,(),roles,expected_lexical=lp,expected_paths=p) is not None:continue
        for k in rng.permutation(len(known[end]))[:8]:
            ri,rpath=known[end][k]
            if rpath[1]==mid:continue
            rc=key(vocab[ri]);ref=f.read(rc,(),roles,expected_lexical=lp,expected_paths=p)
            if ref is None or ref.query.paths[0][-1].paths!=(rpath,):continue
            pairs.append(dict(cue=cue,mid=mid,end=end,reference_cue=rc,ref_path=rpath));used.add(mid);endpoints.add(end);break
        if len(pairs)>=3:break
    if len(pairs)<3:return dict(seed=seed,qualified=False,reason='fewer than three eligible actual source acquisition contrasts',cases=len(pairs))
    cal_rows=[]
    for ep in rng.permutation(sorted(set(known)-endpoints)):
        for k in rng.permutation(len(known[ep]))[:6]:
            i,path=known[ep][k];cue=key(vocab[i]);q=f.read(cue,(),roles,expected_lexical=lp,expected_paths=p)
            if q is not None and np.linalg.norm(q.field)>0:cal_rows.append((cue,q));break
        if len(cal_rows)==3:break
    if len(cal_rows)<3:return dict(seed=seed,qualified=False,reason='fewer than three independent calibration source paths')
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False;columns=core.moe_cortex.columns
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+334131+k,gain=1.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in columns];warm=0.
    for word in ('standing','turn slowly','observe','move forward','stay still','walking','remember','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(word))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    fixed=[pin(c.dendrite.w_syn) for c in columns];ticks=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    root=digest();snap=core.export_runtime_state();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore_state(s,g,tr,nr,pr):
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(s,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(pr);assert g==digest();core.moe_cortex.capture_zone_afferents=True
    def restore():restore_state(snap,root,rt,rn,rr)
    def install(field):
        norm=float(np.linalg.norm(field));img=[physical_image(c.dendrite) for c in columns];clock=int(core.chemistry.tick)
        for c in columns:
            x=torch.as_tensor(np.array(field,copy=True),dtype=c.dendrite.rich.dtype,device=c.dendrite.rich.device);c.dendrite.set_rich(x,absent=norm<=1e-12);c.dendrite.gain=1.
        assert all(equal_image(a1,physical_image(c.dendrite)) for a1,c in zip(img,columns));assert fixed==[pin(c.dendrite.w_syn) for c in columns] and int(core.chemistry.tick)==clock
    def collect(cue,n):
        nonlocal ticks
        sp=[];me=[];vol=[];dose=0.;x=torch.as_tensor(cue,dtype=columns[0].dendrite.w_syn.dtype,device=columns[0].dendrite.w_syn.device)
        for _ in range(n):
            v=core._single_tick_cortical_step(x,hippocampal_learning_override=False);sp.append(v.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());me.append(v.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]));ff=v.zone_event_frames[0].zone_afferents[:,0].detach().float().cpu().numpy()
            for k,c in enumerate(columns):dose+=(c.dendrite.gain*float(np.linalg.norm(ff[k])))**2*float(c.dendrite.rich.square().sum())
        ticks+=n;assert fixed==[pin(c.dendrite.w_syn) for c in columns];return tuple(np.stack(t) for t in (sp,me,vol)),dose
    def same(a1,b):return all(np.array_equal(x,y) for x,y in zip(a1,b))
    def residual(x,z):return tuple(a-b for a,b in zip(x,z))
    def metrics(x,y):return {k:float(np.mean((a-b)**2)) for k,a,b in zip(('spike_mse','mesh_mse','branch_mse'),x,y)}
    allresults={};cal=[]
    try:
        def root_beta(beta):
            restore()
            for d in owners:d.center_basal_drive=False;d.orange_center_fraction=beta
        baseline=None
        for beta in (0.,.125,.25,.375,.5,.75,1.):
            sp=0.;contrast=[]
            for cue,q in cal_rows:
                root_beta(beta);prefix,_=collect(cue,8);z,_=collect(cue,16);root_beta(beta);p0,_=collect(cue,8);assert same(prefix,p0);install(q.field);v,_=collect(cue,16);sp+=float(z[0].sum());contrast.append(float(np.mean((v[0]-z[0])**2)))
            if baseline is None:baseline=sp
            cal.append(dict(beta=beta,baseline_spikes=sp,source_spike_contrast=float(np.mean(contrast)),feasible=.65*baseline<=sp<=1.35*baseline))
        selected=min((x for x in cal if x['feasible']),key=lambda x:(-x['source_spike_contrast'],x['beta']))['beta'];lexical=a.lexical;atlas=a.paths.atlas
        for config,beta in ('stock',0.),('selected',selected):
            paths=TypedRelationComposition(atlas,sources,split_fallback=True);a=LexicalPathAuthority(lexical,paths);f=LexicalPathField(a);p=paths.pin();results=[]
            def root_config():root_beta(beta)
            for j,row in enumerate(pairs):
                cue=row['cue'];rc=row['reference_cue'];before=a.query(cue,(),roles,expected_lexical=lp,expected_paths=p);assert before.status=='unresolved-path' and f.read(cue,(),roles,expected_lexical=lp,expected_paths=p) is None;oldref=f.read(rc,(),roles,expected_lexical=lp,expected_paths=p);assert oldref is not None
                root_config();refprefix,_=collect(rc,16);install(oldref.field);known_before,dr=collect(rc,16);root_config();p0,_=collect(rc,16);assert same(p0,refprefix);known_zero,_=collect(rc,16)
                root_config();prefix,_=collect(cue,16);bound=core.export_runtime_state();bd=digest();brt=torch.random.get_rng_state();brn=np.random.get_state();brr=random.getstate();clock=int(core.chemistry.tick)
                new=held[row['mid']];p2=a.paths.admit_source(new,expected_pin=p);assert int(core.chemistry.tick)==clock and not a.verify(before,cue,(),expected_lexical=lp,expected_paths=p2);fresh=f.read(cue,(),roles,expected_lexical=lp,expected_paths=p2);ref2=f.read(rc,(),roles,expected_lexical=lp,expected_paths=p2);wrong=f.read(pairs[(j+1)%len(pairs)]['reference_cue'],(),roles,expected_lexical=lp,expected_paths=p2);assert fresh is not None and np.linalg.norm(fresh.field)>0 and ref2 is not None and wrong is not None and np.array_equal(oldref.field,ref2.field);assert f.verify(fresh,cue,(),expected_lexical=lp,expected_paths=p2)
                install(fresh.field);actual,da=collect(cue,16)
                restore_state(bound,bd,brt,brn,brr);install(np.zeros(256));zero,dz=collect(cue,16);restore_state(bound,bd,brt,brn,brr);install(wrong.field);bad,db=collect(cue,16);restore_state(bound,bd,brt,brn,brr);install(fresh.field);replay,_=collect(cue,16);assert same(actual,replay)
                root_config();p0,_=collect(rc,16);assert same(p0,refprefix);install(ref2.field);known_after,_=collect(rc,16);assert same(known_before,known_after)
                r=metrics(residual(actual,zero),residual(known_after,known_zero));b=metrics(residual(bad,zero),residual(known_after,known_zero));z=metrics(residual(zero,zero),residual(known_after,known_zero));results.append(dict(new_source=True,stale_refused=True,live_no_reset=True,unaffected_field_exact=True,unaffected_physical_exact=True,exact_replay=True,actual_vs_zero=metrics(actual,zero),actual_vs_wrong=metrics(actual,bad),actual_reference=r,wrong_reference=b,zero_reference=z,dose=[da,db,dr],spikes_changed=not np.array_equal(actual[0],zero[0])));p=p2;print(seed,j+1,results[-1],flush=True)
            allresults[config]=results
        assert input_weights(core)==fixed_input;return dict(seed=seed,qualified=True,arms=allresults,calibration=cal,selected_beta=selected,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,exact_replay=sum(map(len,allresults.values())),new_sources_per_arm=len(pairs))
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);held=held_rows(a.assets/'oewn'/'english-wordnet-2025-json.zip',data[4],data[5]);panels=[]
    for seed in (334101,334111,334121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:
            with fractional_center_context(FrozenSourceAfferent):x=run(core,seed,data,held)
            panels.append(x);print(seed,x,flush=True)
        finally:core.close()
        report=dict(scope='actual new source acquisition under independently calibrated fractional basal centering vs stock, identical source additions, native wrong/zero/reference controls',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
