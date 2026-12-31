"""Fresh exact phase-conditioned long native Mesh trajectory."""
from __future__ import annotations
import argparse,base64,json,random
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME,world
from experiments.knowledge_core_unification.hkb.superposition import Memory as HMemory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.global_merge.native_memory_response import code,interact
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,Pair,learn_theta
from ziwago.organism.trainer_handoff import data_sha256
from ..y266.gain import GainPlan

SEEDS=(22001,22003,22007)
CUES=(("Describe this sensor observation.","Read the current sample."),
      ("What does the instrument indicate?","Summarize the measurement."),
      ("Interpret the recorded condition.","State the verified reading."),
      ("Report the observed status.","What was registered by the sensor?"),
      ("Give the documented value.","Describe the current evidence."))
SPLITS=('fit','val','gaincal','held')
COUNTS=(12,8,8,8)
ANCHORS=(.35,.55,.75)
MID=(.4,.5,.6,.7)
HELD=((.4,.7),(.6,.5),(.5,.4),(.7,.6))
def pack(x):
    x=np.ascontiguousarray(x,dtype='<f4');raw=x.tobytes()
    return dict(shape=list(x.shape),sha256=sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
def unpack(o):
    raw=base64.b64decode(o['base64'],validate=True)
    assert sha256(raw).hexdigest()==o['sha256']
    return np.frombuffer(raw,dtype='<f4').reshape(o['shape']).astype(float)
def windows(v,width):
    if width==256:return [v[i] for i in range(3,len(v),4)]
    if width==512:return [np.r_[v[i-2],v[i]] for i in range(3,len(v),4)]
    raise ValueError('native working width')

def capture(core,seed,torch,checkpoint=None):
    from ziwago.cortex.spiking_language import SpikingLanguageLoop
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    loop=core.spiking_language_loop
    W=loop.mesh_vector_encoder.detach().float().cpu().contiguous().clone()
    assert W.shape==(128,256)
    enc=pack(W.numpy());w=world(seed+20000,36);body=w.body
    a=HMemory.acquire(body,('sense',),width=256,seed=seed);b=HMemory.acquire(body,('sense',),width=512,seed=seed)
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist()
    mesh=core.moe_cortex.synaptic_mesh
    recurrent=dict(targets=mesh.recurrent_targets.detach().cpu().numpy().tolist(),weights=pack(mesh.recurrent_connection_weights.detach().float().cpu().numpy()),
                   initial=pack(mesh.population_state.detach().float().cpu().numpy().reshape(128)),base_retention=float(mesh.base_retention))
    recurrent_pin=sha256(json.dumps(recurrent,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    base=core.export_runtime_state();pin=digest()
    rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate())
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0;rows=[];checked=False
    manifest=dict(seed=seed,owner=pin,encoder=enc['sha256'],recurrent=recurrent_pin,clock=list(start),protocol='Y287-4+24-v2-source-map')
    if checkpoint is not None and checkpoint.exists():
        saved=json.loads(checkpoint.read_text())
        if saved['manifest']!=manifest:raise RuntimeError('resume owner mismatch')
        rows=saved['rows'];checked=saved['native_projection_verified'];ticks=28*len(rows)
    def save():
        if checkpoint is not None:
            tmp=checkpoint.with_suffix(checkpoint.suffix+'.tmp')
            tmp.write_text(json.dumps(dict(manifest=manifest,rows=rows,native_projection_verified=checked),separators=(',',':'),allow_nan=False))
            tmp.replace(checkpoint)
    idx=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2])
        if digest()!=pin:raise RuntimeError('rollback mismatch')
    off=0
    for part,count,texts in zip(SPLITS,COUNTS,CUES[:4],strict=True):
        for i,who in enumerate(names[off:off+count]):
            key=(*HOME,'sense','agent',who,'patient');fa=factual(body,_probe(key));aa=a.recover(key);bb=b.recover(key)
            assert aa[0]==bb[0]=='recovered' and a.current() and b.current()
            np.testing.assert_allclose(values(aa[1]),values(bb[1]),atol=1e-8,rtol=0.)
            np.testing.assert_allclose(values(aa[1]),values(fa.paired),atol=1e-8,rtol=0.)
            z=code(aa[1]);text=texts[i%2];ids=core.encode_text(text)
            cue=core.compute_stimulus_vec64(ids).detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
            schedules=(tuple((.2,g) for g in ANCHORS) if part in ('fit','val') else ((.2,MID[i%4]),))
            ref={}
            for schedule in schedules:
              for sign in (-1,1):
                if idx<len(rows):
                    previous=rows[idx];assert previous['source']==who and previous['split']==part and previous['sign']==sign and previous['gains']==list(schedule) and previous['pins']==list(fa.evidence.pins) and previous['cue']==text
                    q=unpack(previous['vectors'])[:4]
                    if sign not in ref:ref[sign]=q.copy()
                    else:assert np.array_equal(ref[sign],q)
                    idx+=1;continue
                restore();raw=[];project=[];winners=[];frames=[];inputs=[];phys=[]
                for window,g in enumerate(schedule):
                    x=torch.as_tensor(interact(cue,sign*z,g),dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
                    inputs.append(x.detach().float().cpu().contiguous().numpy().copy())
                    for _ in range(4 if window==0 else 24):
                        out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);f=out.zone_event_frames[-1];frames.append(f)
                        q=f.mesh_activity.detach().float().cpu().mean(dim=0).reshape(-1).contiguous()
                        hit=int(torch.count_nonzero(f.mesh_final_source>=0).item());v=q if hit else torch.zeros_like(q)
                        raw.append(q.numpy().copy());project.append((v@W).numpy().copy());winners.append(hit)
                        fs=f.mesh_final_source;chem=f.chemistry
                        phys.append(dict(tick=int(f.tick_id),source_map=fs.detach().cpu().reshape(128).tolist(),zonal=hit,recurrent=int(torch.count_nonzero(fs==-2).item()),silent=int(torch.count_nonzero(fs==-1).item()),
                            zone_spike_counts=(f.spikes_by_zone.detach().float().cpu().sum(dim=(1,2))).tolist(),
                            active_zones=list(map(int,f.active_zone_ids)),chemistry=None if chem is None else dict(tick=int(chem.tick_id),phase=chem.phase,
                              global_state={k:float(v) for k,v in chem.global_state.items()},zone_state=chem.zone_state.detach().double().cpu().numpy().tolist())))
                dt=28;ticks+=dt
                end=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));assert end==(start[0]+dt,start[1]+dt)
                raw=np.stack(raw);project=np.stack(project)
                if sign not in ref:ref[sign]=project[:4].copy()
                else:assert np.array_equal(ref[sign],project[:4])
                if not checked:
                    SpikingLanguageLoop.cortical_features(loop,SimpleNamespace(zone_event_frames=tuple(frames)))
                    bins=torch.nn.functional.adaptive_avg_pool1d(torch.as_tensor(project).T.unsqueeze(0),loop.temporal_bins).squeeze(0).T
                    np.testing.assert_allclose(loop.last_mesh_vector_bins.detach().cpu().numpy(),bins.numpy(),atol=2e-6,rtol=1e-6)
                    checked=True
                assert torch.equal(loop.mesh_vector_encoder.detach().float().cpu(),W)
                rows.append(dict(split=part,source=who,cue=text,ids=list(map(int,ids)),pins=list(fa.evidence.pins),
                                 sign=sign,gains=list(schedule),winners=winners,physiology=phys,raw=pack(raw),vectors=pack(project),inputs=pack(np.stack(inputs)),cue_vector=pack(cue)))
                idx+=1
                if len(rows)%8==0:save()
            save();print(seed,part,i,flush=True)
        off+=count
    restore()
    return dict(seed=seed,physical_ticks=ticks,owner_pin=pin,clock=start,encoder=enc,native_projection_verified=checked,
                memory256=a.generation,memory512=b.generation,rollback_exact=True,rows=rows,no_native_training=True,recurrent=recurrent,recurrent_pin=recurrent_pin)


def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);seed=a.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    checkpoint=a.out.with_suffix('.partial.json')
    try:c=capture(core,seed,torch,checkpoint)
    finally:core.close()
    out=dict(scope='long phase-aware antipodal native Mesh observation; no native training',assets=ASSETS,torch=torch.__version__,capture=c)
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(a.out)
    if checkpoint.exists():checkpoint.unlink()
if __name__=='__main__':main()
