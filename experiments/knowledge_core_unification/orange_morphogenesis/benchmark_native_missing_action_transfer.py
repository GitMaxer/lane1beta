"""M404: missing action transfer into real native candidate receiver.
FIT/CAL never includes any target action measurement. An inferred inverse
edge and two-hop path from I/O geometry provide zero-shot fields. Privileged
held actual target field only for offline trace comparison. Strong matched
wrong measured edge and population inverse controls; no native output
mask, no weights change, no language correctness claim.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .hapt_observed_transitions import load,PHRASES,HAPT_SHA
from .benchmark_conditional_observer_geometry import obs
from .conditional_observer_geometry import ACTIONS
from dataclasses import replace
from .partial_transition_discovery import PartialTransitionDiscovery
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


def prepare(seed,events,users):
    rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];mapping=dict(zip(ACTIONS,map(int,rng.permutation(ACTIONS))));missing=7
    actions=[a for a in ACTIONS if mapping[a]!=missing]
    def rows(groups):return [replace(obs(events,u,a),action=mapping[a])for u in groups for a in actions]
    f,c=map(rows,(fit,cal));m=PartialTransitionDiscovery(f,c,missing,seed=seed+403100);r=m.read(expected_lease=m.pin())
    if r is None or r.rank!=2:return None
    return m,r,fit,held,mapping,f,c
def run(core,seed,events,prep):
    cols=core.moe_cortex.columns;core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False;theta=input_weights(core)
    for k,c in enumerate(cols):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+404131+k,gain=1.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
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

    m,r,fit,held,mapping,f,c=prep;idx={v:k for k,v in mapping.items()};target=idx[r.missing]
    partner=next(b if a==r.missing else a for a,b in r.inverse_pairs if r.missing in (a,b));prior=-np.mean([p.values for p in f if p.action==partner],axis=0)
    src={p.source for p in f+c};content={p.content for p in f+c}
    code=np.random.default_rng(seed+404000).choice((-1.,1.),size=(6,3,256))/16.
    def field(v):
        y=np.where(abs(v)>=.05,np.sign(v),0).astype(int)+1;z=np.einsum('ct,ctd->d',np.eye(3)[y],code);return z/np.linalg.norm(z)
    results=[]
    try:
        for i,u in enumerate(held):
            assert m.verify(r,expected_lease=m.pin()) and not r.execution_permitted
            measured=[obs(events,u,idx[a])for a in (partner,*r.query)]
            assert all(p.source not in src and p.content not in content and p.group==f'participant:{u}'for p in measured)
            assert len({p.content for p in measured})==3 and target not in [p.action for p in measured]
            v=[np.asarray(p.values)for p in measured]
            fields={'reverse':field(-v[0]),'composed':field(v[1]+v[2]),'wrong_measured':field(-v[1]),'population':field(prior),'neutral':field(np.zeros(6))}
            # No target sample opened until candidate fields complete.
            actual=obs(events,u,target);assert actual.source not in src and actual.content not in content
            teacher=field(np.asarray(actual.values));fields['teacher']=teacher
            restore(root);cue=core.compute_stimulus_vec64(core.encode_text(PHRASES[target])).detach().float().cpu().numpy().reshape(-1).copy();collect(cue,12);boundary=save()
            traj={};dose={}
            for name,a in fields.items():
                assert abs(np.linalg.norm(a)-1.)<1e-12
                restore(boundary);install(a);traj[name],dose[name]=collect(cue,16)
            restore(boundary);install(fields['reverse']);repeat,_=collect(cue,16);assert same(repeat,traj['reverse'])
            out={name:dict(field_cos=float(v@teacher),physical=mse(traj[name],traj['teacher']),dose=dose[name])for name,v in fields.items()if name!='teacher'}
            row=dict(held_row=i,opaque_target=r.missing,reverse_partner=partner,queries=r.query,reverse_replay_exact=True,teacher_dose=dose['teacher'],metrics=out)
            results.append(row);print(seed,row,flush=True)
        assert input_weights(core)==theta
        return dict(seed=seed,qualified=True,cases=results,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm)
    finally:restore(root)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in range(403201,403207):
        prep=prepare(seed,events,users)
        if prep is None:
            panels.append(dict(seed=seed,qualified=False,cases=[],physical_ticks=0,warm_ticks=0));print(seed,'qualification refused',flush=True)
        else:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
            try:panels.append(run(core,seed,events,prep))
            finally:core.close()
        report=dict(scope='detached unqualified native Flat; real HAPT entire action omitted FIT/CAL; learned reverse and two-hop transfer versus actual held target teacher; same cue/Theta and unit input norm, no native language semantics',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels,complete=len(panels)==6,torch=torch.__version__);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
