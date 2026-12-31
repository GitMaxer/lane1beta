"""M391: exact raw alias refusal before candidate native dendritic recruitment.

Actual HAPT observations and stock Flat64 cue; crafted duplicate provenance
alias only. One legitimate independent corroborator produces the same field
as the legacy alias (hence signals alone do not authenticate knowledge).
Matched wrong sign is a distinct semantic code at equal input norm, not
evidence of correct free speech. No native runtime default changes.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .hapt_observed_transitions import load,PHRASES,HAPT_SHA
from .benchmark_evidence_selective_hapt import packet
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
    ids=tuple([f'action:{a}'for a in PHRASES]+[f'channel:{i}'for i in range(6)])
    atlas=RelationAtlas(ids,('delta_positive:+','delta_positive:-'),seed,1024,packed=True,packed_popcount=True)
    cols=core.moe_cortex.columns;core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False;theta=input_weights(core)
    for k,c in enumerate(cols):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+391131+k,gain=1.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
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
    rng=np.random.default_rng(seed+391000);results=[]
    try:
        for act in rng.permutation(list(PHRASES))[:2]:
            ps=[packet(events,int(u),int(act))for u in rng.permutation(users)]
            found=None
            for tar in rng.permutation(ids[6:]):
                for sign in (-1,1):
                    pool=[p for p in ps if ('delta_positive',tar,sign)in p.claims]
                    if len(pool)>=2:found=(str(tar),sign,pool[:2]);break
                if found:break
            assert found;tar,sign,(a,b)=found;alias=EvidencePacket.observe('artificial-copy','artificial-independent',a.subject,a.raw_pin,a.claims)
            legacy=IndependentEvidenceJournal(atlas,[a]);lp=legacy.add(alias,expected_pin=legacy.owner.pin());old=field(legacy.owner.query(a.subject,'delta_positive',tar,expected_pin=lp));assert np.linalg.norm(old)>0
            strict=StrictEvidenceHistory(atlas,[a]);p=strict.pin();restore(root);cue=core.compute_stimulus_vec64(core.encode_text(PHRASES[int(act)])).detach().float().cpu().numpy().reshape(-1).copy();collect(cue,12);boundary=save();clock=int(core.chemistry.tick);before=digest()
            try:strict.add(alias,expected_pin=p)
            except ValueError:pass
            else:raise AssertionError
            assert p==strict.pin() and before==digest() and int(core.chemistry.tick)==clock
            missing=field(strict.query(a.subject,'delta_positive',tar,expected_pin=p));assert not missing.any()
            install(missing);guarded,d0=collect(cue,16)
            restore(boundary);install(np.zeros(256));zero,_=collect(cue,16);assert same(guarded,zero)
            restore(boundary);install(old);copied,d1=collect(cue,16)
            restore(boundary);q=strict.add(b,expected_pin=p);new=field(strict.query(a.subject,'delta_positive',tar,expected_pin=q));assert np.array_equal(old,new)
            install(new);legit,d2=collect(cue,16);assert same(copied,legit)
            restore(boundary);opp=atlas.contribution('delta_positive:-' if sign==1 else 'delta_positive:+',tar)[:256].astype(float);opp/=np.linalg.norm(opp);install(opp);wrong,d3=collect(cue,16)
            restore(boundary);install(new);repeat,_=collect(cue,16);assert same(legit,repeat)
            results.append(dict(action=int(act),target=tar,alias_no_publish=True,guard_zero_exact=True,legacy_alias_legit_exact=True,legit_replay_exact=True,guard_vs_legacy=mse(guarded,copied),legit_vs_wrong_equal_norm=mse(legit,wrong),dose=[d0,d1,d2,d3],legit_spikes_changed=not np.array_equal(legit[0],guarded[0])));print(seed,results[-1],flush=True)
        assert input_weights(core)==theta
        return dict(seed=seed,cases=results,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm)
    finally:restore(root)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in (391101,391111,391121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:panels.append(run(core,seed,events,users))
        finally:core.close()
        report=dict(scope='detached unqualified native Flat; actual HAPT source alias guard plus legitimate independently observed sign; no speech/semantic advantage claim',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels,complete=len(panels)==3,torch=torch.__version__);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
