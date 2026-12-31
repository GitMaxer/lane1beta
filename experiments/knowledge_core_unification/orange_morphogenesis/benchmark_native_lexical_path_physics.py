"""M309 live Flat receives current composed lexical knowledge field.
Select independent observed two-hop paths sharing a final synset for paired
word contrasts (selection only). Ordinary Flat 64D word cue routes to a
source-qualified single observed sense. Endpoint and bound intermediate
geometry enter actual dendritic rich afferents, no decoder. Cross-word
physical similarity compared to equal-norm unrelated/sham, and direct
endpoint hash control; no natural language or unique HDC advantage assumed.
One actual intermediate edge revoke at unchanged cue/Theta, no live reset.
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
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,data):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;a,key,keys,input_pin=prepare(core,seed,data);f=LexicalPathField(a);lp=a.lexical.pin();pp=a.paths.pin();roles=('hypernym','hypernym');rng=np.random.default_rng(seed+309001);groups=defaultdict(list)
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
        if len(pairs)==4:break
    if len(pairs)<3:return dict(seed=seed,qualified=False,reason='fewer than three independent complete paired endpoint groups',groups=len(pairs))
    n=len(pairs);core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False;columns=core.moe_cortex.columns
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+309131+k,gain=1.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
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
        sp=[];me=[];vol=[];dose=0.;x=torch.as_tensor(cue,dtype=columns[0].dendrite.w_syn.dtype,device=columns[0].dendrite.w_syn.device)
        for _ in range(n1):
            v=core._single_tick_cortical_step(x,hippocampal_learning_override=False);sp.append(v.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());me.append(v.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]));ff=v.zone_event_frames[0].zone_afferents[:,0].detach().float().cpu().numpy()
            for k,c in enumerate(columns):dose+=(c.dendrite.gain*float(np.linalg.norm(ff[k])))**2*float(c.dendrite.rich.square().sum())
        ticks+=n1;assert fixed==[pin(c.dendrite.w_syn) for c in columns];return tuple(np.stack(t) for t in (sp,me,vol)),dose
    def same(a1,b):return all(np.array_equal(x,y) for x,y in zip(a1,b))
    def random_code(k):
        s=int.from_bytes(sha256(str(k).encode()).digest()[:8],'little');return np.random.default_rng(s).choice((-1.,1.),size=256)/16.
    out={m:[] for m in ('endpoint','composed','endpoint_hash','wrong','word_sham','zero')};dose={m:[] for m in out};exact=0
    try:
        for j,pair in enumerate(pairs):
            for t,row in enumerate(pair):
                cue=row['cue'];assert f.verify(row['composed'],cue,(),expected_lexical=lp,expected_paths=pp);fields={'endpoint':row['endpoint'].field,'composed':row['composed'].field,'endpoint_hash':random_code(('hash',row['path'][-1])),'wrong':pairs[(j+(1 if t else 0))%n][t]['composed'].field,'word_sham':random_code(('word',j,t)),'zero':np.zeros(256)};prefix=None;traj={}
                for name,field in fields.items():
                    restore();p0,_=collect(cue,16)
                    if prefix is None:prefix=p0
                    else:assert same(prefix,p0)
                    install(field);v,d=collect(cue,16);traj[name]=v;out[name].append(v);dose[name].append(d)
                restore();p0,_=collect(cue,16);assert same(prefix,p0);install(fields['composed']);v,d=collect(cue,16);assert same(v,traj['composed']);exact+=1
        def geom(mode,coord):
            q=[(x[coord]-z[coord]).astype(np.float64).ravel() for x,z in zip(out[mode],out['zero'])];ref=q[::2];held=q[1::2];m=np.asarray([[np.mean((x-y)**2) for x in ref] for y in held]);margin=np.min(m+np.eye(n)*1e9,axis=1)-np.diag(m);return dict(strict_top1=int(np.sum(margin>1e-15)),correct_distance=float(np.mean(np.diag(m))),other_distance=float(np.mean(m[~np.eye(n,dtype=bool)])),nearest_margin=float(np.mean(margin)),nonzero=sum(float(np.linalg.norm(x))>1e-12 for x in q))
        stats={m:{k:geom(m,i) for i,k in enumerate(('spikes','mesh','branch'))}|{'mean_dose':float(np.mean(dose[m]))} for m in out};
        # Fixed query and cue, actual source withdrawal; other lexical cue
        # from different intermediary remains bit-identical. Old numeric
        # field is used only as explicitly labelled counterfactual control.
        row=pairs[0][0];other=pairs[0][1];cue=row['cue'];restore();prefix,_=collect(cue,16);install(row['composed'].field);exposure,_=collect(cue,16);bound=core.export_runtime_state();bd=digest();brt=torch.random.get_rng_state();brn=np.random.get_state();brr=random.getstate();clock=int(core.chemistry.tick);sub=row['path'][1];dest=row['path'][2];src=next(s for s in sources if s.subject==sub);p2=a.paths.revoke(sub,roles[1],dest,expected_pin=pp,expected_source=src.digest());assert not f.verify(row['composed'],cue,(),expected_lexical=lp,expected_paths=p2);new=f.read(cue,(),roles,expected_lexical=lp,expected_paths=p2);unaffected=f.read(other['cue'],(),roles,expected_lexical=lp,expected_paths=p2);assert new is not None and np.linalg.norm(new.field)==0 and unaffected is not None and np.array_equal(unaffected.field,other['composed'].field);assert int(core.chemistry.tick)==clock
        install(new.field);actual,_=collect(cue,16)
        def restore_bound():
            for c,d in zip(columns,owners):c.dendrite=d
            core.load_runtime_state(bound,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(brt);np.random.set_state(brn);random.setstate(brr);assert digest()==bd
        restore_bound();install(np.zeros(256));zero,_=collect(cue,16);assert same(actual,zero);restore_bound();install(row['composed'].field);old,_=collect(cue,16);restore();p0,_=collect(other['cue'],16);install(unaffected.field);other_after,_=collect(other['cue'],16);assert same(other_after,out['composed'][1]);assert input_weights(core)==input_pin
        return dict(seed=seed,qualified=True,groups=n,word_queries=2*n,exact_replay=exact,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,metrics=stats,withdrawal=dict(stale_refused=True,update_empty=True,unaffected_field_exact=True,unaffected_physical_exact=True,live_no_reset=True,zero_exact=True,branch_delta=float(np.mean((actual[2]-old[2])**2)),mesh_delta=float(np.mean((actual[1]-old[1])**2)),spike_changed=not np.array_equal(actual[0],old[0])))
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);panels=[]
    for seed in (309101,309111,309121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='ordinary Flat 64D source-qualified lexical composition read into actual dendrites, shared endpoint paired word contrasts and live actual source withdrawal; no decoder or language claim',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
