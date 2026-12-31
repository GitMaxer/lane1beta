"""M342 existing known subject M revision in continuously running Flat.
Two controlled observation packets contain distinct actually recorded
parent edges from one source archive. Fixed 64D cue, weights and initial
physiology; no reset at revision boundary. Compare stale-old (counterfactual
only), alternate wrong source, zero, and separate same-endpoint known route.
"""
import argparse,json,random
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .benchmark_oewn_relation_composition import oracle
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import WIKI_SHA,WIKI_URL
from .benchmark_observed_source_revision import packet
from .lexical_path_field import LexicalPathField
from .typed_relation_composition import TypedRelationComposition
from .lexical_path_authority import LexicalPathAuthority
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,data):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;base,key,keys,fixed_input=prepare(core,seed,data,transactional_index=True);bf=LexicalPathField(base);lp=base.lexical.pin();bp=base.paths.pin();roles=('hypernym','hypernym');rng=np.random.default_rng(seed+342001);known=defaultdict(list);potential=[];src={s.subject:s for s in sources}
    for i,ss in sorted(membership.items()):
        if len(ss)!=1:continue
        sid=next(iter(ss));path,un=oracle(graph,sid,roles)
        if not un and len(path)==1:known[path[0][-1]].append((i,path[0]))
        ts={t for r,t in graph[sid] if r=='hypernym'}
        if len(ts)==1:
            mid=next(iter(ts));ends=sorted(t for r,t in graph.get(mid,()) if r=='hypernym')
            if len(ends)>=2 and mid in src:potential.append((i,sid,mid,ends))
    pairs=[];used=set();endpoints=set()
    for j in rng.permutation(len(potential)):
        i,sid,mid,ends=potential[j]
        if mid in used:continue
        cand=[t for t in ends if t in known and t not in endpoints]
        if len(cand)<2:continue
        refs={}
        for end in cand:
            for k in rng.permutation(len(known[end]))[:8]:
                ri,path=known[end][k]
                if path[1]==mid or path[0]==sid:continue
                rc=key(vocab[ri]);ref=bf.read(rc,(),roles,expected_lexical=lp,expected_paths=bp)
                if ref is not None and ref.query.paths[0][-1].paths==(path,):refs[end]=(rc,path);break
        if len(refs)<2:continue
        cue=key(vocab[i]);q=base.query(cue,(),roles,expected_lexical=lp,expected_paths=bp)
        if q is None or q.lexical.membership_receipt is None or len(q.paths)!=1 or q.paths[0][0]!=sid:continue
        ends=sorted(refs);e0,e1=ends[:2];s=src[mid];other={e for e in s.edges if e[0]!='hypernym'};s0=packet(s,other|{('hypernym',e0)});s1=packet(s,other|{('hypernym',e1)})
        pairs.append(dict(cue=cue,sid=sid,mid=mid,old=e0,new=e1,oldsrc=s0,newsrc=s1,old_ref=refs[e0][0],new_ref=refs[e1][0]));used.add(mid);endpoints.update((e0,e1))
        if len(pairs)>=3:break
    if len(pairs)<3:return dict(seed=seed,qualified=False,reason='fewer than three independent real known-subject revision pairs',cases=len(pairs),potential=len(potential))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False;columns=core.moe_cortex.columns
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+342131+k,gain=1.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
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
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def residual(x,z):return tuple(a-b for a,b in zip(x,z))
    def metrics(x,y):return {k:float(np.mean((a-b)**2)) for k,a,b in zip(('spike_mse','mesh_mse','branch_mse'),x,y)}
    results=[]
    try:
        # Keep all other actual observed sources unchanged, each case receives
        # its own separate current owner exactly to avoid cross-case mutations.
        for j,row in enumerate(pairs):
            path_owner=TypedRelationComposition(base.paths.atlas,[row['oldsrc'] if s.subject==row['mid'] else s for s in sources],split_fallback=True,prepared_prefix=True,shard_fallback=True);a=LexicalPathAuthority(base.lexical,path_owner);f=LexicalPathField(a);p=path_owner.pin();cue=row['cue'];rc=row['new_ref']
            old=f.read(cue,(),roles,expected_lexical=lp,expected_paths=p);ref=f.read(rc,(),roles,expected_lexical=lp,expected_paths=p);control=f.read(row['old_ref'],(),roles,expected_lexical=lp,expected_paths=p)
            assert old is not None and old.query.paths[0][-1].paths==((row['sid'],row['mid'],row['old']),) and ref is not None and control is not None
            restore();rp,_=collect(rc,16);install(ref.field);ref_before,dr=collect(rc,16);restore();rp2,_=collect(rc,16);assert same(rp,rp2);refzero,_=collect(rc,16)
            restore();cp,_=collect(cue,16);install(old.field);oldhistory,_=collect(cue,16);bound=core.export_runtime_state();bd=digest();brt=torch.random.get_rng_state();brn=np.random.get_state();brr=random.getstate();clock=int(core.chemistry.tick)
            p2=path_owner.replace_source(row['newsrc'],expected_pin=p,expected_source=row['oldsrc'].digest());assert int(core.chemistry.tick)==clock and not f.verify(old,cue,(),expected_lexical=lp,expected_paths=p2)
            fresh=f.read(cue,(),roles,expected_lexical=lp,expected_paths=p2);ref2=f.read(rc,(),roles,expected_lexical=lp,expected_paths=p2);control2=f.read(row['old_ref'],(),roles,expected_lexical=lp,expected_paths=p2);wrong=f.read(pairs[(j+1)%len(pairs)]['new_ref'],(),roles,expected_lexical=lp,expected_paths=p2)
            assert fresh is not None and fresh.query.paths[0][-1].paths==((row['sid'],row['mid'],row['new']),) and f.verify(fresh,cue,(),expected_lexical=lp,expected_paths=p2) and ref2 is not None and control2 is not None and wrong is not None and np.array_equal(ref.field,ref2.field) and np.array_equal(control.field,control2.field)
            install(fresh.field);actual,da=collect(cue,16) # actual uninterrupted newly current M
            restore_state(bound,bd,brt,brn,brr);install(old.field);stale,ds=collect(cue,16) # counterfactual only; old receipt was refused
            restore_state(bound,bd,brt,brn,brr);install(wrong.field);bad,db=collect(cue,16)
            restore_state(bound,bd,brt,brn,brr);install(np.zeros(256));zero,_=collect(cue,16)
            restore_state(bound,bd,brt,brn,brr);install(fresh.field);replay,_=collect(cue,16);assert same(replay,actual)
            restore();rp2,_=collect(rc,16);assert same(rp,rp2);install(ref2.field);ref_after,_=collect(rc,16);assert same(ref_before,ref_after)
            tgt=residual(ref_after,refzero);result=dict(known_subject_revision=True,field_changed=not np.array_equal(fresh.field,old.field),stale_receipt_refused=True,unaffected_field_exact=True,unaffected_native_reference_exact=True,exact_replay=True,actual_vs_old=metrics(actual,stale),actual_vs_wrong=metrics(actual,bad),actual_vs_zero=metrics(actual,zero),actual_reference=metrics(residual(actual,zero),tgt),stale_reference=metrics(residual(stale,zero),tgt),wrong_reference=metrics(residual(bad,zero),tgt),zero_reference=metrics(residual(zero,zero),tgt),dose=[da,ds,db,dr],spikes_changed=not np.array_equal(actual[0],stale[0]));results.append(result);print(seed,j+1,result,flush=True)
        assert input_weights(core)==fixed_input;return dict(seed=seed,qualified=True,cases=results,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,exact_replay=len(results))
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);panels=[]
    for seed in (342101,342111,342121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data);panels.append(x);print(seed,x,flush=True)
        finally:core.close()
        report=dict(scope='controlled existing source revision between two actual observed source packet subsets, fixed native cue and frozen weights, no reset, independent source reference; no natural-language claim',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
