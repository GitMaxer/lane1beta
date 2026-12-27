"""Small controlled synthetic-vocabulary native Flat geometry benchmark."""
import copy,gc,hashlib,json,random,statistics,sys,time,os
from pathlib import Path
import numpy as np, psutil, torch
sys.path.insert(0,"tests")
from test_v19_spiking_language import tiny_core
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.son_reflection import SONReflectiveColumn
from ziwago.organism.physiology import OrganismPhysiology
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256

z,w,dev=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
torch.set_num_threads(min(2,len(os.sched_getaffinity(0))))
random.seed(19);np.random.seed(19);torch.manual_seed(19);torch.cuda.manual_seed_all(19)
if dev=="cuda":
    torch.cuda.set_per_process_memory_fraction(.60)
    torch.cuda.reset_peak_memory_stats()
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
c=tiny_core()
cfg=copy.deepcopy(c.life.cfg)
cfg.ticks_per_token=1
del c.life
c.collect_telemetry=False
c.moe_cortex=SparselyGatedCorticalMoE(z,w,64,seed=19,collect_telemetry=False)
c.son_column=SONReflectiveColumn(w,z,64,seed=19)
c.chemistry=OrganismPhysiology(z)
c.spiking_language_loop=CoincidenceLanguageLoop(c.moe_cortex,seed=20,collect_telemetry=False)
c.spiking_language_loop.ensure_tokens([7,9,31])
c.enable_integrated_organism(cfg)
# Same explicit deterministic, eventful afferent fixture as prior native handoff probe.
for col in c.moe_cortex.columns:
    col.pyr.cfg.stochastic=False
    col.pyr.cfg.c_m=.1
    col.pyr.cfg.refractory=0
    col.w_ff.w_slow.fill_(2.)
    col.w_ff.mask.fill_(True)
    col.w_ff.enable_block_sparse=False
c.learning_enabled=False
c.life.learning_enabled=False
c.spiking_language_loop.learning_enabled=False
c.to(dev)
assert c.moe_cortex.w_router.device.type==dev
inp=torch.full((64,),3.,device=dev)
def sync():
    if dev=="cuda":torch.cuda.synchronize()
def step():
    out=c.life.present(c,inp,plastic_override=False,hippocampal_learning_override=False,route_lock_ids=[0,1])
    # Explicit synthetic token positions, matching Flat contextual_cortical_step.
    out.language_onset = (int(c.moe_cortex.global_clock_tick)-1)%8==0
    feat=c.spiking_language_loop.cortical_features(out)
    assert len(out.zone_event_frames)==1
    return out.zone_event_frames[0],feat.detach().clone()
def hash_array(x):return hashlib.sha256(x.tobytes()).hexdigest()
for i in range(4):step()
sync()
anchor=c.export_runtime_state()
digest=data_sha256(anchor)
tick0=c.moe_cortex.global_clock_tick
warm_rss=psutil.Process().memory_info().rss/2**20
times=[];peaks=[];restores=[];rows=[]
for rep in range(3):
    if dev=="cuda":torch.cuda.reset_peak_memory_stats()
    sync()
    t=time.perf_counter()
    evidence=[step() for _ in range(8)]
    sync()
    times.append(time.perf_counter()-t)
    if dev=="cuda":peaks.append(torch.cuda.max_memory_allocated()/2**20)
    tick_count=int(c.moe_cortex.global_clock_tick-tick0)
    raster=np.stack([f.spikes_by_zone.detach().cpu().numpy()!=0 for f,_ in evidence])
    vec=np.stack([v.cpu().numpy() for _,v in evidence])
    frames=[int(f.tick_id) for f,_ in evidence]
    assert np.isfinite(vec).all()
    rows.append({"native_ticks":tick_count,"tick_ids":frames,
        "spike_counts":raster.reshape(8,-1).sum(axis=1).tolist(),
        "eventful_ticks":int(raster.reshape(8,-1).any(axis=1).sum()),
        "feature_norms":np.linalg.norm(vec,axis=1).tolist(),
        "raster_sha256":hash_array(raster),"feature_sha256":hash_array(vec)})
    if rep==0:np.savez(f"/tmp/native-scale-{z}-{w}-{dev}.npz",raster=raster,features=vec)
    del evidence,raster,vec
    c.load_runtime_state(anchor,remove_missing_attributes=True)
    equal=data_sha256(c.export_runtime_state())==digest
    restores.append(equal)
    if not equal:break
print(json.dumps({"zones":z,"width":w,"neurons":z*w,"device":dev,"cpu_threads":torch.get_num_threads(),
    "warmup_ticks":4,"measured_ticks_per_repeat":8,"seconds":times,
    "median_ms_per_tick":statistics.median(times)*1000/8,
    "peak_allocated_mib":max(peaks) if peaks else None,"rss_mib_after_anchor":warm_rss,
    "strict_restore":restores,"same_device_raster_repeatable":len(set(r["raster_sha256"] for r in rows))==1,
    "same_device_features_repeatable":len(set(r["feature_sha256"] for r in rows))==1,
    "repeats":rows}))
assert all(restores) and len(restores)==3
