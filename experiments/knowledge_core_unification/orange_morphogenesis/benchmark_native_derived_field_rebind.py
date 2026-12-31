"""M253: native physical rebind from a field *derived from HKB packets*.
Same prior, cue, Theta and native prefix, deterministic source withdrawal,
reconstruct current M from retained source packets rather than zeroing all M.
Offline true observed future, mispaired field and stale controls; no output
training or direct answer selection. Single writer detached research.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_derived_experience_field import actual_packets
from .derived_experience_field import DerivedExperienceField
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,data):
    owner,r,prior,target,fi,ca,he,packet,qual=data
    def model(receipts):return DerivedExperienceField(owner,receipts,expected_generation=owner.digest(),**qual)
    def predict(m,i):return m.predict(owner,prior[i],expected_generation=owner.digest())
    first=model(r);P,_=np.linalg.qr(np.random.default_rng(seed+253031).normal(size=(256,47)),mode='reduced')
    # Use two disjoint held queries selected independently of errors.
    ids=he[:2];old=np.stack([predict(first,i) for i in ids]);other=np.stack([predict(first,i) for i in he[2:4]])
    # Register actual unrelated held observation *after* initial model built;
    # it is not included in the chart or evaluation queries.
    owner.revise((packet(he[-1],'validate'),),expected_digest=owner.digest())
    try:predict(first,ids[0])
    except ValueError:pass
    else:raise AssertionError('stale original admitted')
    fresh=model(r);np.testing.assert_array_equal(np.stack([predict(fresh,i) for i in ids]),old)
    # Fixed initial six FIT sources are withdrawn, before seeing held target.
    retained=r[6:];core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False
    columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.as_tensor(old[0]@P.T,dtype=c.dendrite.w_syn.dtype),seed=seed+253131+k,gain=2.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in columns];cue=core.compute_stimulus_vec64(core.encode_text('What happens next?')).detach().clone();warm=0.
    for q in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    fixed=[pin(c.dendrite.w_syn) for c in columns];ticks=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    root=digest();snap=core.export_runtime_state();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest()
    def install(field):
        field=field@P.T;img=[physical_image(c.dendrite) for c in columns]
        for c in columns:
            x=torch.as_tensor(field,dtype=c.dendrite.rich.dtype,device=c.dendrite.rich.device);c.dendrite.set_rich(x,absent=float(torch.linalg.vector_norm(x))<=1e-12)
        assert all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(img,columns));assert fixed==[pin(c.dendrite.w_syn) for c in columns]
    def collect(n,lease=None,i=None,expected=None):
        nonlocal ticks
        sp=[];me=[];vol=[]
        for _ in range(n):
            if lease is not None:np.testing.assert_array_equal(predict(lease,i),expected)
            q=core._single_tick_cortical_step(cue,hippocampal_learning_override=False)
            sp.append(q.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());me.append(q.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        ticks+=n;assert fixed==[pin(c.dendrite.w_syn) for c in columns];return tuple(np.stack(t) for t in (sp,me,vol))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    # Capture true qualified source-specific common prefixes, before revocation.
    prefixes=[]
    try:
        for j,i in enumerate(ids):restore();install(old[j]);prefixes.append(collect(32,fresh,i,old[j]))
        owner.revise(revocations=tuple(r[:6]),expected_digest=owner.digest());refusals=1
        for fn in (lambda:predict(fresh,ids[0]),lambda:model(r)):
            try:fn()
            except ValueError:refusals+=1
            else:raise AssertionError('revoked source model admitted')
        current=model(retained);new=np.stack([predict(current,i) for i in ids]);new_other=np.stack([predict(current,i) for i in he[2:4]]);cases=[]
        for j,i in enumerate(ids):
            # Native replay of prefix was authorized at its historical moment;
            # stale input used only in offline isolated matched control, never current read.
            stale=old[j];correct=new[j];true=target[i];mis=new_other[j];mis=mis*min(1.0,np.linalg.norm(correct)/max(np.linalg.norm(mis),1e-12));out={}
            for k,field in [('current',correct),('stale',stale),('zero',np.zeros(47)),('mispair',mis),('teacher',true),('current_reference',correct)]:
                restore();install(stale);prefix=collect(32);assert same(prefix,prefixes[j]);install(field)
                out[k]=collect(32,current,i,correct) if k=='current' else collect(32)
            assert same(out['current'],out['current_reference']);T=out['teacher']
            metrics={k:dict(spike_hamming=float(np.mean(v[0]!=T[0])),mesh_mse=float(np.mean((v[1]-T[1])**2)),branch_mse=float(np.mean((v[2]-T[2])**2))) for k,v in out.items() if k not in ('teacher','current_reference')}
            cases.append(dict(exact_reference=True,changed_spikes=not np.array_equal(out['current'][0],out['stale'][0]),changed_mesh=not np.array_equal(out['current'][1],out['stale'][1]),field_l2=float(np.linalg.norm(correct-stale)),numeric_mse=dict(current=float(np.mean((correct-true)**2)),stale=float(np.mean((stale-true)**2)),zero=float(np.mean(true**2))),metrics=metrics))
        return dict(seed=seed,qualified=True,source_receipts=len(r),retained=len(retained),refusals=refusals,old_rank=fresh.rank,new_rank=current.rank,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,case_results=cases,rollback_exact=True)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seeds=(253101,253111,253121);results=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in seeds:
        if any(z['seed']==seed for z in results):continue
        data=actual_packets(seed,rs,X,Y,B,G,C);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:result=run(core,seed,data);results.append(result);print(result,flush=True)
        finally:core.close()
        report=dict(scope='source-derived HKB M only, actual native rebind on fixed prior/cue/Theta after withdrawal of six FIT sources, physical continuity and matched offline trajectories, no native decoder activation',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=results,complete=len(results)==len(seeds));t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
