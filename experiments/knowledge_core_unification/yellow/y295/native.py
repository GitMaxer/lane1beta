"""Fresh cue-only native Mesh local acquisition, fixed source cohorts and controls."""
from __future__ import annotations
import argparse,base64,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME,world
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.global_merge.native_memory_response import code,interact
from ziwago.organism.trainer_handoff import data_sha256
from ..y250.readout import target,LAMBDAS
SEEDS=(22101,22103,22107)
BASIS=('Describe the recorded observation of {}.','What does the instrument show for {}?')
CAL=('State the present reading for {}.','Interpret the sensor report for {}.')
QUERIES=('What is the documented condition of {}?','Report the observed status for {}.','What measurement was registered for {}?')
ARMS=('aligned','shuffled','no_update')

def pack(a,dtype='<f4'):
    x=np.ascontiguousarray(a,dtype=dtype);b=x.tobytes()
    return dict(shape=list(x.shape),dtype=x.dtype.str,sha256=sha256(b).hexdigest(),base64=base64.b64encode(b).decode())
def unpack(o):
    b=base64.b64decode(o['base64'],validate=True);assert sha256(b).hexdigest()==o['sha256']
    return np.frombuffer(b,dtype=o['dtype']).reshape(o['shape']).copy()

def fit(x,y,calx,caly):
    mean=x.mean(0);z=x-mean;scale=max(float(np.sqrt(np.mean(np.sum(z*z,axis=1)))),1e-12)
    z=z/scale;v=(calx-mean)/scale;ym=y.mean(0);K=z@z.T;grid=[];Bs=[]
    for l in LAMBDAS:
        alpha=np.linalg.solve(K+l*np.eye(len(z)),y-ym)
        B=z.T@alpha/scale;Bs.append(B);grid.append(float(np.mean(((calx-mean)@B+ym-caly)**2)))
    i=min(range(len(grid)),key=lambda i:(grid[i],LAMBDAS[i]));B=Bs[i];b=ym-mean@B
    return B,b,dict(lam=LAMBDAS[i],grid=grid)

def native(core,seed,torch,checkpoint=None):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def arr(t):return t.detach().float().cpu().contiguous().numpy().copy()
    mesh=core.moe_cortex.synaptic_mesh;loop=core.spiking_language_loop
    def weights():return dict(zone=pack(arr(mesh.zone_connection_weights)),recurrent=pack(arr(mesh.recurrent_connection_weights)))
    def frozen():
        return {k:sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,t in dict(zone_targets=mesh.zone_targets,recurrent_targets=mesh.recurrent_targets,mesh_encoder=loop.mesh_vector_encoder,temporal_encoder=loop.temporal_encoder,projector=loop.w_projector,router=core.moe_cortex.w_router).items()}
    frozen_pin=frozen();initial_weights=weights()
    w=world(seed+20000,28);body=w.body;m=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist()
    groups=dict(basis=names[:12],cal=names[12:20],old=names[20:24],new=names[24:]);truth={}
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');a=m.recover(key);b=large.recover(key);f=factual(body,_probe(key))
        assert a[0]==b[0]=='recovered' and f.evidence.status=='observed' and not f.conflict_mask and m.current() and large.current()
        np.testing.assert_allclose(values(a[1]),values(b[1]),atol=1e-8,rtol=0.);np.testing.assert_allclose(values(a[1]),values(f.paired),atol=1e-8,rtol=0.)
        truth[s]=dict(pins=list(f.evidence.pins),target=target(a[1]).tolist(),code=code(a[1]).tolist(),key=key)
    def stimulus(s,template,bound):
        text=template.format(s);ids=core.encode_text(text);x=arr(core.compute_stimulus_vec64(ids)).reshape(64).astype(float)
        return text,list(map(int,ids)),interact(x,np.array(truth[s]['code']),.75) if bound else x
    def snapshot():
        return core.export_runtime_state(),digest(),(torch.random.get_rng_state(),np.random.get_state(),random.getstate()),(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    def restore(state):
        base,pin,rng,_=state;core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2])
        if digest()!=pin:raise RuntimeError('exact runtime rollback failure')
    base=snapshot();manifest=dict(seed=seed,owner=base[1],frozen=frozen_pin,initial_weights=initial_weights,anatomy=dict(zone=pack(mesh.zone_targets.detach().cpu().numpy(),'<i8'),recurrent=pack(mesh.recurrent_targets.detach().cpu().numpy(),'<i8'),learning_rate=float(mesh.learning_rate),base_retention=float(mesh.base_retention)),groups=groups,memory256=m.generation,memory512=large.generation,truth=truth,protocol='Y295-v3-physical-credit-observation')
    # JSON-normalize tuple/list metadata only; numerical arrays use explicit native bytes.
    manifest=json.loads(json.dumps(manifest,sort_keys=True,allow_nan=False))
    result=dict(manifest=manifest,calibration=[],initial=[],arms={})
    if checkpoint is not None and checkpoint.exists():
        saved=json.loads(checkpoint.read_text())
        if saved['manifest']!=manifest:raise RuntimeError('checkpoint owner/teacher/source mismatch')
        result=saved
    def save():
        if checkpoint is not None:
            tmp=checkpoint.with_suffix('.tmp');tmp.write_text(json.dumps(result,separators=(',',':'),allow_nan=False));tmp.replace(checkpoint)
    def run(s,template,bound=False,teacher=None,arm=None):
        text,ids,x=stimulus(s,template,bound);a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
        begin=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));raw=[];counts=[];frames=[];update=None;first=None;why='no_zonal_event'
        trace_start=None if arm is None else dict(zone=pack(arr(mesh.eligibility)),recurrent=pack(arr(mesh.recurrent_eligibility)))
        for i in range(4):
            prior_population=None if arm is None else arr(mesh.population_state).reshape(128)
            out=core._single_tick_cortical_step(a,hippocampal_learning_override=False);f=out.zone_event_frames[-1]
            assert int(f.tick_id)==int(mesh.last_tick_id)
            r=arr(f.mesh_activity).reshape(128);n=int(torch.count_nonzero(f.mesh_final_source>=0).item());raw.append(r);counts.append(n)
            ch=f.chemistry;mod=0. if ch is None else float(ch.global_state.get('f_mod',0.))
            frames.append(dict(tick=int(f.tick_id),phase=None if ch is None else ch.phase,f_mod=mod,zonal=n,
                da=None if ch is None else ch.plasticity_at(int(f.tick_id)).da_phasic,nmda=None if ch is None else ch.plasticity_at(int(f.tick_id)).nmda_gain))
            if arm is not None:frames[-1]['current_trace']=dict(zone=pack(arr(mesh.eligibility)),recurrent=pack(arr(mesh.recurrent_eligibility)))
            if n and first is None:
                first=i
                if arm is not None:
                    if arm=='no_update':why='control_no_update';continue
                    if ch is None or ch.phase!='awake' or mod<=0:why='chemical_gate_closed';continue
                    key=tuple(truth[s]['key']);fact=factual(body,_probe(key))
                    if not m.current() or fact.evidence.status!='observed' or fact.conflict_mask or tuple(fact.evidence.pins)!=tuple(truth[s]['pins']):raise RuntimeError('stale source during physical credit')
                    # The teacher target is externally qualified; sham assigns a different currently qualified source.
                    key2=tuple(truth[teacher]['key']);f2=factual(body,_probe(key2))
                    if f2.evidence.status!='observed' or f2.conflict_mask or tuple(f2.evidence.pins)!=tuple(truth[teacher]['pins']):raise RuntimeError('stale teacher')
                    credit=(np.array(truth[teacher]['target'])-(r.astype(float)@B+b))@B.T
                    norm=float(np.linalg.norm(credit))
                    if norm<=1e-12:why='zero_credit';continue
                    credit=credit/norm;z=mesh.eligibility.detach().clone();rv=mesh.recurrent_eligibility.detach().clone()
                    prior=weights();prior_z=arr(mesh.zone_connection_weights);prior_r=arr(mesh.recurrent_connection_weights)
                    v=torch.as_tensor(credit,dtype=mesh.zone_connection_weights.dtype,device=mesh.zone_connection_weights.device)
                    delta=mesh.learn(v[None],eligibility_by_tick=(z,),recurrent_eligibility_by_tick=(rv,),plasticity_by_tick=(ch.plasticity_at(int(f.tick_id)),),temporal_credit_denominator=1,task_modulation=mod)
                    after=weights();dz=arr(mesh.zone_connection_weights)-prior_z;dr=arr(mesh.recurrent_connection_weights)-prior_r;calc=float(np.sqrt(np.sum(dz*dz)+np.sum(dr*dr)))
                    assert abs(delta-calc)<=2e-6 and np.isfinite(delta)
                    physical=dict(prior=pack(prior_population),spikes=pack(arr(f.spikes_by_zone).reshape(2,128)),zone_weights=pack(arr(f.zone_weights)),zone_state=pack(arr(ch.zone_state)),ach=float(ch.global_state.get('ach',.5)),p_release=float(ch.global_state.get('p_release',1.)),ne_gain=pack(arr(f.mesh_ne_surprise_gain)),final_source=pack(f.mesh_final_source.detach().cpu().numpy().reshape(128),'<i8'))
                    update=dict(physical=physical,tick=int(f.tick_id),teacher=teacher,credit=pack(credit),raw_credit_norm=norm,zonal_trace=pack(arr(z)),recurrent_trace=pack(arr(rv)),before={k:v['sha256'] for k,v in prior.items()},after={k:v['sha256'] for k,v in after.items()},after_weights=after,delta=float(delta),zonal_delta=pack(dz),recurrent_delta=pack(dr))
                    why='local_update' if delta>0 else 'zero_native_delta'
        end=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));assert end==(begin[0]+4,begin[1]+4) and frozen()==frozen_pin
        return dict(source=s,cue=text,ids=ids,bound=bound,input=pack(x),pins=truth[s]['pins'],raw=pack(np.stack(raw)),winners=counts,frames=frames,first=first,update=update,status=why,trace_start=trace_start)
    def feature(r):
        return np.zeros(128,float) if r['first'] is None else unpack(r['raw'])[r['first']].astype(float)
    if not result['calibration']:
        for part,templates in (('basis',BASIS),('cal',CAL)):
            for s in groups[part]:
                for t in templates:
                    restore(base);r=run(s,t,True);r['split']=part;result['calibration'].append(r)
        restore(base);save()
    calibration=result['calibration'];assert len(calibration)==40
    if any(v['first'] is None for v in calibration):
        restore(base);result['status']='calibration_event_refused';result['physical_ticks']=160;return result
    def xy(part):
        rr=[v for v in calibration if v['split']==part];return np.stack([feature(v) for v in rr]),np.stack([truth[v['source']]['target'] for v in rr])
    B,b,model=fit(*xy('basis'),*xy('cal'));model.update(B=pack(B,'<f8'),b=pack(b,'<f8'));result['decoder']=model
    def evaluate(state):
        rr=[]
        for s in groups['old']+groups['new']:
            for j,t in enumerate(QUERIES):
                restore(state);r=run(s,t);r['query_index']=j;r['prediction']=(feature(r)@B+b).tolist();rr.append(r)
        restore(state);return rr
    if not result['initial']:
        result['initial']=evaluate(base);save()
    for arm in ARMS:
        if arm in result['arms']:continue
        restore(base);phases={}
        for part in ('old','new'):
            names2=groups[part];train=[]
            for _ in range(4):
                for i,s in enumerate(names2):
                    teacher=names2[(i+1)%4] if arm=='shuffled' else s
                    train.append(run(s,QUERIES[0],teacher=teacher,arm=arm))
            trained=snapshot();phases[part]=dict(training=train,read=evaluate(trained),weights=weights(),owner=trained[1])
            assert digest()==trained[1];print(seed,arm,part,'updates',sum(r['update'] is not None and r['update']['delta']>0 for r in train),flush=True)
        result['arms'][arm]=phases;restore(base);save()
    restore(base);assert weights()==initial_weights and frozen()==frozen_pin
    result.update(status='complete',physical_ticks=1216,rollback_exact=True)
    return result

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    checkpoint=a.out.with_suffix('.partial.json')
    try:c=native(core,a.seed,torch,checkpoint)
    finally:core.close()
    out=dict(scope='isolated local native Mesh.write acquisition; actual source-specific cue-only; no autonomous full-organism learning',assets=ASSETS,torch=torch.__version__,capture=c)
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(a.out)
    if checkpoint.exists():checkpoint.unlink()
if __name__=='__main__':main()
