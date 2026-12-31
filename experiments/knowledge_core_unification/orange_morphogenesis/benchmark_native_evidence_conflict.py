"""M378 live source-evidence conflict interrupts current native rich field.
Actual independent HAPT participant measurements, known authored action cue
through ordinary Flat64 (subject is given by observed annotation, not
learned lexical routing). Same cue/weights, no reset at conflict or
restoration. Stale field only counterfactual, actual conflict exact zero.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_hapt_effects import load,HAPT_SHA,PHRASES
from .benchmark_independent_evidence_hapt import packet
from .independent_evidence_owner import IndependentEvidenceOwner
from .typed_semantic_microzone import RelationAtlas
from .flat_lexical_path_fixture import input_weights
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256
def select(events,users,seed):
    rng=np.random.default_rng(seed+378000);cases=[]
    for act in rng.permutation(list(PHRASES)):
        ps=[packet(events,int(u),int(act)) for u in rng.permutation(users)]
        for t in rng.permutation([f'channel:{i}'for i in range(6)]):
            pos=[p for p in ps if ('delta_positive',t,1)in p.claims];neg=[p for p in ps if ('delta_positive',t,-1)in p.claims]
            if len(pos)>=2 and len(neg)>=1:cases.append((int(act),str(t),pos[:2],neg[0]));break
            if len(neg)>=2 and len(pos)>=1:cases.append((int(act),str(t),neg[:2],pos[0]));break
        if len(cases)>=3:break
    return cases
def run(core,seed,events,users):
    cases=select(events,users,seed);assert len(cases)==3;atlas=RelationAtlas(tuple([f'action:{a}'for a in PHRASES]+[f'channel:{i}'for i in range(6)]),('delta_positive:+','delta_positive:-'),seed,1024,packed=True,packed_popcount=True);columns=core.moe_cortex.columns;core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False;input_pin=input_weights(core)
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+378131+k,gain=1.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in columns];warm=0.
    for word in ('standing','turn slowly','observe','move forward','stay still','walking','remember','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(word))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    fixed=[pin(c.dendrite.w_syn)for c in columns];ticks=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def save():return (core.export_runtime_state(),digest(),torch.random.get_rng_state(),np.random.get_state(),random.getstate())
    root=save()
    def restore(state):
        s,g,tr,nr,pr=state
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(s,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(pr);assert g==digest();core.moe_cortex.capture_zone_afferents=True
    def install(field):
        norm=float(np.linalg.norm(field));img=[physical_image(c.dendrite) for c in columns];clock=int(core.chemistry.tick)
        for c in columns:
            x=torch.as_tensor(np.array(field,copy=True),dtype=c.dendrite.rich.dtype,device=c.dendrite.rich.device);c.dendrite.set_rich(x,absent=norm<=1e-12);c.dendrite.gain=1.
        assert all(equal_image(a1,physical_image(c.dendrite))for a1,c in zip(img,columns));assert fixed==[pin(c.dendrite.w_syn)for c in columns] and int(core.chemistry.tick)==clock
    def collect(cue,n):
        nonlocal ticks
        sp=[];me=[];vol=[];dose=0.;x=torch.as_tensor(cue,dtype=columns[0].dendrite.w_syn.dtype,device=columns[0].dendrite.w_syn.device)
        for _ in range(n):
            v=core._single_tick_cortical_step(x,hippocampal_learning_override=False);sp.append(v.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());me.append(v.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy()for c in columns]));ff=v.zone_event_frames[0].zone_afferents[:,0].detach().float().cpu().numpy()
            for k,c in enumerate(columns):dose+=(c.dendrite.gain*float(np.linalg.norm(ff[k])))**2*float(c.dendrite.rich.square().sum())
        ticks+=n;assert fixed==[pin(c.dendrite.w_syn)for c in columns];return tuple(np.stack(t)for t in (sp,me,vol)),dose
    def same(a,b):return all(np.array_equal(x,y)for x,y in zip(a,b))
    def mse(a,b):return dict(zip(('spikes','mesh','branch'),[float(np.mean((x-y)**2))for x,y in zip(a,b)]))
    def field(o,r,p):
        assert o.verify(r,expected_pin=p)
        if r.status not in ('positive','negative') or r.typed_witness is None:return np.zeros(256)
        role=r.role+(':+' if r.status=='positive' else ':-');assert (r.subject,r.target)in r.typed_witness.paths
        v=atlas.contribution(role,r.target)[:256].astype(float);return v/np.linalg.norm(v)
    results=[]
    try:
        for i,(act,target,initial,contra)in enumerate(cases):
            s=f'action:{act}';ca,ct,ci,cc=cases[(i+1)%len(cases)];other=f'action:{ca}';o=IndependentEvidenceOwner(atlas,initial+ci,min_groups=2);p=o.pin();r=o.query(s,'delta_positive',target,expected_pin=p);control=o.query(other,'delta_positive',ct,expected_pin=p);old=field(o,r,p);control0=field(o,control,p);assert np.linalg.norm(old)>0 and np.linalg.norm(control0)>0
            restore(root);cue=core.compute_stimulus_vec64(core.encode_text(PHRASES[act])).detach().float().cpu().numpy().reshape(-1).copy();collect(cue,12);install(old);seen,_=collect(cue,16);boundary=save();clock=int(core.chemistry.tick);q=o.add(contra,expected_pin=p);assert int(core.chemistry.tick)==clock and not o.verify(r,expected_pin=q);conflict=o.query(s,'delta_positive',target,expected_pin=q);assert conflict.status=='conflict' and conflict.typed_witness is None
            new=field(o,conflict,q);assert np.linalg.norm(new)==0;assert np.array_equal(control0,field(o,o.query(other,'delta_positive',ct,expected_pin=q),q))
            install(new);actual,d0=collect(cue,16);after=save()
            restore(boundary);install(old);stale,d1=collect(cue,16);restore(boundary);install(np.zeros(256));zero,_=collect(cue,16);assert same(actual,zero)
            restore(after);clock=int(core.chemistry.tick);r2=o.withdraw(contra.source,expected_pin=q,expected_source=contra.digest());assert int(core.chemistry.tick)==clock and not o.verify(conflict,expected_pin=r2);fresh=o.query(s,'delta_positive',target,expected_pin=r2);v=field(o,fresh,r2);assert np.array_equal(v,old) and np.array_equal(control0,field(o,o.query(other,'delta_positive',ct,expected_pin=r2),r2))
            install(v);restored,d2=collect(cue,16);restore(after);install(np.zeros(256));stay0,_=collect(cue,16);restore(after);install(v);replay,_=collect(cue,16);assert same(restored,replay)
            results.append(dict(conflict_current_zero=True,consensus_field_restored=True,unrelated_field_exact=True,stale_rejections=2,conflict_zero_replay_exact=True,restoration_replay_exact=True,withdrawal_vs_stale=mse(actual,stale),restoration_vs_zero=mse(restored,stay0),dose=[d0,d1,d2],conflict_spikes_changed=not np.array_equal(actual[0],stale[0]),restoration_spikes_changed=not np.array_equal(restored[0],stay0[0])));print(seed,i+1,results[-1],flush=True)
        assert input_weights(core)==input_pin;return dict(seed=seed,cases=results,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,exact_replay=2*len(results))
    finally:restore(root)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in (378101,378111,378121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,events,users);panels.append(x);print(seed,x,flush=True)
        finally:core.close()
        report=dict(scope='actual independent HAPT observed conflict and restoration in continuously running native Flat under known annotated action cue, no learned language routing or fact inference',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
