"""M395 actual native receiver preservation of predictive geometry.
Independent HAPT target used as privileged offline physical teacher only.
Current source-derived forecast, unconditional, other-observer forecast,
simple nearest and equal-norm coordinate sham; no output mask or weights
changed. This is branch/mesh trace fidelity, not language correctness.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .hapt_observed_transitions import load,PHRASES,HAPT_SHA
from .benchmark_conditional_observer_geometry import obs
from .conditional_observer_geometry import ACTIONS
from .calibrated_observer_geometry import CalibratedObserverGeometry
from .independent_evidence_owner import EvidencePacket
from .independent_evidence_journal import IndependentEvidenceJournal
from .strict_evidence_history import StrictEvidenceHistory
from .typed_semantic_microzone import RelationAtlas
from .local_dendritic_intervention import pin
from copy import deepcopy
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

# Same physical-state fields as M89, kept dependency-light for this benchmark.
DYNAMIC_FIELDS=('branch_v','plateau','bap_time','bursts','_last_branch_act','_last_on','_last_somatic_pred','_last_somatic_target','_ca_fraction_last','theta_ca','theta_ca_base','last_somatic_fep_error','last_somatic_fep_error_available','last_apical_fep_error','last_apical_fep_error_available')
def physical_image(tree):
    return {k:deepcopy(getattr(tree,k))for k in DYNAMIC_FIELDS}
def equal_image(a,b):
    return set(a)==set(b) and all(torch.equal(a[k],b[k])if torch.is_tensor(a[k]) and torch.is_tensor(b[k]) else a[k]==b[k]for k in a)

def input_weights(core):
    x=core.vsa_encoder;return (pin(x.hashed_sdr.micro_weights),pin(x.w_proj),pin(x.base_active_bins),x.hashed_sdr.learn_updates)

def run(core,seed,events,users):
    cols=core.moe_cortex.columns;core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False;theta=input_weights(core)
    for k,c in enumerate(cols):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+395131+k,gain=1.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in cols];warm=0.
    for word in ('standing','turn slowly','observe','move forward','stay still','walking','remember','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(word))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    fixed=[pin(c.dendrite.w_syn)for c in cols];ticks=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def save():return (core.export_runtime_state(),digest(),torch.random.get_rng_state(),np.random.get_state(),random.getstate())
    root=save()
    def restore(state):
        s,g,tr,nr,pr=state
        for c,d in zip(cols,owners):c.dendrite=d
        core.load_runtime_state(s,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(pr);assert g==digest();core.moe_cortex.capture_zone_afferents=True
    def install(field):
        norm=float(np.linalg.norm(field));img=[physical_image(c.dendrite) for c in cols];clock=int(core.chemistry.tick)
        for c in cols:
            x=torch.as_tensor(np.array(field,copy=True),dtype=c.dendrite.rich.dtype,device=c.dendrite.rich.device);c.dendrite.set_rich(x,absent=norm<=1e-12);c.dendrite.gain=1.
        assert all(equal_image(a,b)for a,b in zip(img,[physical_image(c.dendrite)for c in cols])) and fixed==[pin(c.dendrite.w_syn)for c in cols] and int(core.chemistry.tick)==clock
    def collect(cue,n):
        nonlocal ticks
        sp=[];me=[];vol=[];dose=0.;x=torch.as_tensor(cue,dtype=cols[0].dendrite.w_syn.dtype,device=cols[0].dendrite.w_syn.device)
        for _ in range(n):
            v=core._single_tick_cortical_step(x,hippocampal_learning_override=False);sp.append(v.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());me.append(v.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy()for c in cols]));ff=v.zone_event_frames[0].zone_afferents[:,0].detach().float().cpu().numpy()
            for k,c in enumerate(cols):dose+=(c.dendrite.gain*float(np.linalg.norm(ff[k])))**2*float(c.dendrite.rich.square().sum())
        ticks+=n;assert fixed==[pin(c.dendrite.w_syn)for c in cols];return tuple(np.stack(t)for t in (sp,me,vol)),dose
    def same(a,b):return all(np.array_equal(x,y)for x,y in zip(a,b))
    def mse(a,b):return dict(zip(('spikes','mesh','branch'),[float(np.mean((x-y)**2))for x,y in zip(a,b)]))
    def field(r):
        if r.status not in ('positive','negative') or r.typed_witness is None:return np.zeros(256)
        role=r.role+(':+' if r.status=='positive' else ':-');assert (r.subject,r.target)in r.typed_witness.paths
        v=atlas.contribution(role,r.target)[:256].astype(float);return v/np.linalg.norm(v)

    rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];order=tuple(map(int,rng.permutation(ACTIONS)));query,targets=order[:3],order[3:];act=targets[0]
    f=[obs(events,u,a)for u in fit for a in ACTIONS];c=[obs(events,u,a)for u in cal for a in ACTIONS];m=CalibratedObserverGeometry(f,c,query,targets)
    code=np.random.default_rng(seed+395000).choice((-1.,1.),size=(6,3,256))/16.;perm=np.random.default_rng(seed+395001).permutation(256)
    def vector(p):
        z=np.einsum('ct,ctd->d',p,code);return z/np.linalg.norm(z)
    def onehot(y):
        v=np.asarray(y.values);return np.eye(3)[np.where(abs(v)>=.05,np.sign(v),0).astype(int)+1]
    def get(u):
        s=m.start(f'participant:{u}',expected_lease=m.pin());prior=m.predict(s,expected_session=s.pin());assert m.verify(s,prior,expected_session=s.pin())
        a=m.choose(s,expected_session=s.pin());measurement=None
        if a is not None:
            measurement=obs(events,u,a);s=m.observe(s,measurement,expected_session=s.pin(),requested_action=a)
        q=m.predict(s,expected_session=s.pin());assert m.verify(s,q,expected_session=s.pin()) and not q.execution_permitted
        return s,prior.probabilities[0],q.probabilities[0],measurement
    # True and alternative observer forecasts each use a measurement actually
    # belonging to their declared observer; sham is never installed as an
    # authorized field for the target observer outside this diagnostic.
    profiles={u:get(u)for u in held};results=[]
    try:
        for i,u in enumerate(held):
            s,p0,p,measurement=profiles[u];alt=profiles[held[(i+1)%len(held)]][2]
            nearest=p0
            if measurement is not None:
                rows=[obs(events,v,measurement.action)for v in fit];X=np.asarray([a.values for a in rows]);scale=np.maximum(X.std(0),.01);d=np.linalg.norm((X-np.asarray(measurement.values))/scale,axis=1);idx=int(np.argmin(d));near=.85*onehot(obs(events,fit[idx],act))+.15/3.;nearest=p0+m.weight*(near-p0)
            # Held target opened only after all predictions prepared.
            y=onehot(obs(events,u,act));teacher=vector(y)
            fields={'teacher':teacher,'context':vector(p),'prior':vector(p0),'other_observer':vector(alt),'nearest':vector(nearest),'permuted':vector(p)[perm]}
            restore(root);cue=core.compute_stimulus_vec64(core.encode_text(PHRASES[act])).detach().float().cpu().numpy().reshape(-1).copy();collect(cue,12);boundary=save()
            traj={};dose={}
            for name,v in fields.items():
                assert abs(np.linalg.norm(v)-1.)<1e-12
                restore(boundary);install(v);traj[name],dose[name]=collect(cue,16)
            restore(boundary);install(fields['context']);repeat,_=collect(cue,16);assert same(repeat,traj['context'])
            out={name:dict(field_cos=float(v@teacher),physical=mse(traj[name],traj['teacher']),dose=dose[name])for name,v in fields.items()if name!='teacher'}
            row=dict(held_row=i,query=None if measurement is None else measurement.action,target=act,context_replay_exact=True,teacher_dose=dose['teacher'],metrics=out)
            results.append(row);print(seed,row,flush=True)
        assert input_weights(core)==theta
        return dict(seed=seed,shrinkage=m.shrinkage,context_weight=m.weight,cases=results,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm)
    finally:restore(root)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in (393101,393102,393103):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:panels.append(run(core,seed,events,users))
        finally:core.close()
        report=dict(scope='detached unqualified native Flat; actual HAPT source-held predicted geometric field versus privileged held target teacher; equal input norm, fixed cue/Theta; no native language semantics',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels,complete=len(panels)==3,torch=torch.__version__);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
