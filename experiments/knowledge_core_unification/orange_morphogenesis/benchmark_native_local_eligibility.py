"""M363 source-independent local physiological eligibility in native AMPA.
Measure previous comparator margins from source-free actual cue replay;
yoke same per-cell gate schedule to source/wrong/hash/zero; permutation
control same distribution. Equal raw drive energy, no threshold change.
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
from .sparse_basal_source_sender import sparse_basal_context
from .local_eligibility_sender import LocalEligibilitySender,eligibility
from .native_margin_capture import capture_margins
from ziwago.cortex.column import CorticalColumn
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,data):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;a,key,keys,input_pin=prepare(core,seed,data,transactional_index=True);f=LexicalPathField(a);lp=a.lexical.pin();pp=a.paths.pin();roles=('hypernym','hypernym');rng=np.random.default_rng(seed+363001);groups=defaultdict(list)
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
    if len(pairs)<4:return dict(seed=seed,qualified=False,reason='fewer than four independent complete paired endpoint groups',groups=len(pairs))
    held_pairs=pairs;n=len(held_pairs);core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False;columns=core.moe_cortex.columns
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+363131+k,gain=1.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in columns];warm=0.
    for word in ('standing','turn slowly','observe','move forward','stay still','walking','remember','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(word))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    fixed=[pin(c.dendrite.w_syn) for c in columns];ticks=0;senders={id(c):LocalEligibilitySender(c.dendrite.n,256,seed+363301+k) for k,c in enumerate(columns)}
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
        sp=[];me=[];vol=[];act=[];tree=[];soma=[];dend=[];direct=[];margin=[];avail=[];down=[];dose=0.;x=torch.as_tensor(cue,dtype=columns[0].dendrite.w_syn.dtype,device=columns[0].dendrite.w_syn.device)
        for _ in range(n1):
            with capture_margins([c.pyr for c in columns]) as record:
                v=core._single_tick_cortical_step(x,hippocampal_learning_override=False)
            mm=[];av=[];dd=[]
            for c in columns:
                mm1,re,down1,ss1=record[id(c.pyr)];mm.append(mm1.cpu().numpy().ravel());av.append((re<=0).cpu().numpy().ravel());dd.append(down1.cpu().numpy().ravel())
            margin.append(np.concatenate(mm));avail.append(np.concatenate(av));down.append(np.concatenate(dd));sp.append(v.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());me.append(v.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]));ff=v.zone_event_frames[0].zone_afferents[:,0].detach().float().cpu().numpy()
            act.append(np.concatenate([c.dendrite._last_branch_act.detach().float().cpu().numpy().ravel().copy() for c in columns]));gs=[]
            for c in columns:
                d=c.dendrite;linear=(d._last_branch_act*d.alpha.unsqueeze(0)).sum(dim=-1);g=8.*torch.tanh(.18*linear+.025*linear.square()) if d.enable_deep_7level else linear.clamp(0.,8.);gs.append(g.detach().float().cpu().numpy().ravel().copy())
            tree.append(np.concatenate(gs));direct.append(np.concatenate([senders[id(c)].last.detach().cpu().numpy().ravel() for c in columns]));soma.append(np.concatenate([c.pyr.v_s.detach().float().cpu().numpy().ravel().copy() for c in columns]));dend.append(np.concatenate([c.pyr.v_d.detach().float().cpu().numpy().ravel().copy() for c in columns]))
            for k,c in enumerate(columns):dose+=(c.dendrite.gain*float(np.linalg.norm(ff[k])))**2*float(c.dendrite.rich.square().sum())
        ticks+=n1;assert fixed==[pin(c.dendrite.w_syn) for c in columns];return tuple(np.stack(t) for t in (sp,me,vol,act,tree,soma,dend,direct,margin,avail,down)),dose
    def same(a1,b):return all(np.array_equal(x,y) for x,y in zip(a1,b))
    def random_code(k):
        s=int.from_bytes(sha256(str(k).encode()).digest()[:8],'little');return np.random.default_rng(s).choice((-1.,1.),size=256)/16.
    allstats={};exact=0
    try:
        # Fixed source gain, local gate from source-free comparator history.
        # All controls share the same source-independent schedule.
        def configure(field,gain=1.5):
            for s in senders.values():s.set(field,gain)
            install(np.zeros(256))
        def clear():
            for s in senders.values():s.gate=None
        perm={id(c):np.random.default_rng(seed+363601+k).permutation(c.dendrite.n) for k,c in enumerate(columns)};offset=np.cumsum([0]+[c.dendrite.n for c in columns]);gate_stats=[]
        with sparse_basal_context(CorticalColumn,senders):
            for mode in ('static','eligible','permuted'):
                out={m:[] for m in ('composed','wrong','hash','zero')};dose={m:[] for m in out}
                for j,pair in enumerate(held_pairs):
                    for t,row in enumerate(pair):
                        cue=row['cue'];wrong=held_pairs[(j+1+t)%n][t];assert f.verify(row['composed'],cue,(),expected_lexical=lp,expected_paths=pp) and f.verify(wrong['composed'],wrong['cue'],(),expected_lexical=lp,expected_paths=pp);fields={'composed':row['composed'].field,'wrong':wrong['composed'].field,'hash':random_code(('endpoint',row['path'][-1])),'zero':np.zeros(256)}
                        restore();clear();configure(np.zeros(256));prefix,_=collect(cue,8);z,_=collect(cue,16);schedule=[]
                        for tick in range(16):
                            prev=prefix if tick==0 else z;ii=-1 if tick==0 else tick-1;g=eligibility(prev[8][ii],prev[9][ii],prev[10][ii]);schedule.append(g)
                        gate_stats.append(float(np.mean(np.stack(schedule)>1)))
                        def trace(field):
                            restore();clear();configure(np.zeros(256));p0,_=collect(cue,8);assert same(prefix,p0);configure(field);parts=[]
                            for i,g in enumerate(schedule):
                                for k,c in enumerate(columns):
                                    v=g[offset[k]:offset[k+1]];senders[id(c)].gate=None if mode=='static' else v if mode=='eligible' else v[perm[id(c)]]
                                v,_=collect(cue,1);parts.append(v)
                            return tuple(np.concatenate([v[k]for v in parts],axis=0) for k in range(len(parts[0])))
                        traj={}
                        for name,field in fields.items():
                            v=trace(field);traj[name]=v;out[name].append(v);dose[name].append(float(np.mean(v[7]**2)))
                        assert same(traj['zero'],z);assert same(trace(fields['composed']),traj['composed']);exact+=1
                def geom(m,coord):
                    q=[(x[coord]-z[coord]).astype(np.float64).ravel() for x,z in zip(out[m],out['zero'])];ref=q[::2];held=q[1::2];mat=np.asarray([[np.mean((x-y)**2) for x in ref] for y in held]);margin=np.min(mat+np.eye(n)*1e9,axis=1)-np.diag(mat);return dict(strict_top1=int(np.sum(margin>1e-15)),correct_distance=float(np.mean(np.diag(mat))),other_distance=float(np.mean(mat[~np.eye(n,dtype=bool)])),nearest_margin=float(np.mean(margin)),nonzero=sum(float(np.linalg.norm(x))>1e-12 for x in q),mean_delta_l2=float(np.mean([np.linalg.norm(x) for x in q])))
                allstats[mode]={m:{k:geom(m,i) for i,k in enumerate(('spikes','mesh','branch_voltage','branch_drive','tree_g','soma_v','dendrite_v','direct_g','margin'))}|{'mean_raw_conductance_dose':float(np.mean(dose[m])),'spike_count':sum(float(v[0].sum()) for v in out[m])} for m in out}
            restore();clear();configure(np.zeros(256));assert input_weights(core)==input_pin
            return dict(seed=seed,qualified=True,groups=n,word_queries=2*n,exact_replay=exact,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,mean_eligible_fraction=float(np.mean(gate_stats)),metrics=allstats)
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);panels=[]
    for seed in (363101,363111,363121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='actual Flat source-current lexical composition, native sparse AMPA source port, source-free prior comparator local conductance gating, static/permuted identical distribution controls, fixed dose before cap, no threshold or output intervention',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
