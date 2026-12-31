"""M251 actual-source HKB qualified chart -> real physical dendritic field.
Existing ExperienceCore is sole source authority. Detached prepared read
qualifies actual observations; explicit single-writer per-tick guard, fresh
unrelated-generation requalification, dependent source withdrawal sets only
rich afferent to zero. Preserve native state and Theta; no live owner lock,
decoder, fact inference or action permission.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_kit_prospective_field_probe import source_fields
from .reliable_chart_delta import principal_delta
from .experience_chart_archive import qualified_pack
from .prepared_experience_chart import PreparedExperienceChart
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS,encode
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def actual_owner(seed,rs,X,Y,B,G,C):
    chosen=[];seen=set()
    for i,g in enumerate(G):
        if g not in seen:chosen.append(i);seen.add(g)
    ix=np.asarray(chosen);x,y,b,g,c=(a[ix] for a in (X,Y,B,G,C))
    m=source_fields(seed,x,y,b,g);fi,ca,he=m['fi'],m['ca'],m['he']
    U=m['bases']['reliable'];p=m['pred'];base=m['base'];true=y/m['scale'];w=true[fi]-base[fi]
    keep=m['raw'][fi,0]>=np.median(m['raw'][fi,0]);_,_,vt=np.linalg.svd(w[keep],full_matrices=True);V=vt[:14].T
    delta=principal_delta(U,V);delta=delta.select(list(range(min(4,delta.rank))))
    model_pin=sha256(U.astype('<f8').tobytes()+V.astype('<f8').tobytes()+encode(['kit-source-chart',seed,m['lambda_']])).hexdigest()
    pins={r['id']:r['pin'] for r in rs};scope='kit-observed-motion';context='prior-to-future-window-v1'
    def identity(i):return 'motion-'+sha256((pins[c[i]]+':'+str(int(ix[i]))).encode()).hexdigest()
    def encode_vec(v):
        q=np.tanh(v/m['scale']);f={};levels={}
        for j,z in enumerate(q):
            a=float(z);f[LABELS[j]]=[max(-a,0.),1.-abs(a),max(a,0.)];levels[LABELS[j]]=int(np.floor(63*abs(a)))
        return f,levels
    def packet(i,part):
        before,bl=encode_vec(b[i,1]);after,al=encode_vec(y[i])
        return event(identity(i),str(g[i]),identity(i),'observed-motion','sensor',partition=part,scope=scope,context=context,time=int(ix[i]),before=before,after=after,before_levels=bl,after_levels=al)
    body=KnowledgeBody('kit-observed-motion-fixture-v1',[identity(i) for i in range(len(ix))]+['sensor'],{'observed-motion':('prior','future')},deep_limit=4096)
    owner=ExperienceCore(body,'kit-derived-chart',scope=scope);receipts=tuple(c.receipt for c in owner.revise(tuple(packet(i,'fit') for i in fi)+tuple(packet(i,'validate') for i in ca),expected_digest=owner.digest()))
    qual=dict(expected_generation=owner.digest(),scope=scope,context=context,model_pin=model_pin);raw=qualified_pack(owner,delta,receipts,**qual)
    # Choose first true held query by actor partition order, not value/error.
    i=he[0];query=p[i]-base[i];P,_=np.linalg.qr(np.random.default_rng(seed+251031).normal(size=(256,47)),mode='reduced')
    z=delta.project(query,U)@P.T
    return dict(owner=owner,receipts=receipts,qual=qual,base=U,raw=raw,query=query,P=P,field=z,unrelated=packet(he[1],'validate'),source_count=len(receipts))
def run(core,seed,data):
    owner=data['owner'];qual=data['qual'];prepared=PreparedExperienceChart(owner,data['raw'],data['base'],data['receipts'],**qual)
    def read(q):
        return q.project(owner,data['query'],expected_generation=owner.digest())@data['P'].T
    initial=read(prepared);np.testing.assert_array_equal(initial,data['field'])
    if np.linalg.norm(initial)<=1e-12:return dict(seed=seed,qualified=False,reason='zero candidate field')
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False
    columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.as_tensor(initial,dtype=c.dendrite.w_syn.dtype),seed=seed+251131+k,gain=2.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in columns];cue=core.compute_stimulus_vec64(core.encode_text('What happens next?')).detach().clone();warm=0.
    for q in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    fixed=[pin(c.dendrite.w_syn) for c in columns]
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    root=digest();snap=core.export_runtime_state();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest()
    ticks=0;qualified_ticks=0
    def install(field):
        img=[physical_image(c.dendrite) for c in columns]
        for c in columns:
            x=torch.as_tensor(field,dtype=c.dendrite.rich.dtype,device=c.dendrite.rich.device);c.dendrite.set_rich(x,absent=float(torch.linalg.vector_norm(x))<=1e-12)
        assert all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(img,columns))
        assert fixed==[pin(c.dendrite.w_syn) for c in columns]
    def collect(n,lease=None):
        nonlocal ticks,qualified_ticks
        s=[];r=[];v=[]
        for _ in range(n):
            if lease is not None:
                z=read(lease);np.testing.assert_array_equal(z,initial);qualified_ticks+=1
            q=core._single_tick_cortical_step(cue,hippocampal_learning_override=False)
            s.append(q.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());r.append(q.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        ticks+=n;assert fixed==[pin(c.dendrite.w_syn) for c in columns]
        return tuple(np.stack(t) for t in (s,r,v))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    refusal=0
    try:
        # Only a qualified field enters the live sender.
        install(initial);a=collect(16,prepared)
        owner.revise((data['unrelated'],),expected_digest=owner.digest())
        try:read(prepared)
        except ValueError:refusal+=1
        else:raise AssertionError('stale prepared generation accepted')
        prepared.close();qual['expected_generation']=owner.digest();fresh=PreparedExperienceChart(owner,data['raw'],data['base'],data['receipts'],**qual)
        # Requalification of unchanged dependencies produces same field,
        # no native clock or physiology reset; take next true physical ticks.
        z=read(fresh);np.testing.assert_array_equal(z,initial);install(z);b=collect(16,fresh)
        owner.revise(revocations=(data['receipts'][0],),expected_digest=owner.digest())
        try:read(fresh)
        except ValueError:refusal+=1
        else:raise AssertionError('revoked prepared generation accepted')
        qual['expected_generation']=owner.digest()
        try:PreparedExperienceChart(owner,data['raw'],data['base'],data['receipts'],**qual)
        except ValueError:refusal+=1
        else:raise AssertionError('revoked source requalified')
        fresh.close()
        # Clear only field, no state reset, no competing owner. Caller
        # can now continue native physiology without stale source access.
        install(np.zeros(256));c=collect(32)
        restore();install(initial);ra=collect(16);rb=collect(16);install(np.zeros(256));rc=collect(32)
        assert same(a,ra) and same(b,rb) and same(c,rc)
        restore();install(initial);sa=collect(16);sb=collect(16);stale=collect(32)
        assert same(a,sa) and same(b,sb)
        return dict(seed=seed,qualified=True,sources=data['source_count'],refusals=refusal,qualified_ticks=qualified_ticks,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,unrelated_physical_exact=True,revoked_physical_reference_exact=True,source_change_spike_difference=not np.array_equal(c[0],stale[0]),source_change_mesh_difference=not np.array_equal(c[1],stale[1]),branch_rms=float(np.sqrt(np.mean((c[2]-stale[2])**2))),rollback_exact=True)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seeds=(250101,250111,250121);results=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in seeds:
        if any(z['seed']==seed for z in results):continue
        model=actual_owner(seed,rs,X,Y,B,G,C);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:r=run(core,seed,model);results.append(r);print(r,flush=True)
        finally:core.close()
        result=dict(scope='real observed KIT source packets -> existing ExperienceCore -> qualified compact chart -> actual rich afferent; unrelated publication exact requalification and dependent revoke -> zero input preserving physiology; single-writer detached harness, no native semantic or concurrency claims',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=results,complete=len(results)==len(seeds))
        t=a.out.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');t.replace(a.out)
