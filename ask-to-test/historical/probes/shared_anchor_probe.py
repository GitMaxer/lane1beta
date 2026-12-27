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

z,w,dev=2,128,"cpu"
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
c.to("cuda").to("cpu")  # materialize same lazy fields before common anchor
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
def run_path(device):
    global dev,inp
    dev=device
    c.to(dev)
    inp=torch.full((64,),3.,device=dev)
    state=c.export_runtime_state()
    match=data_sha256(state)==digest
    diffs=[]
    if not match:
        def walk(a,b,p=()):
            if len(diffs)>=20:return
            if type(a)!=type(b):
                diffs.append({"path":str(p),"reason":"type"});return
            if isinstance(a,dict):
                for k in a.keys()-b.keys():diffs.append({"path":str(p+(k,)),"reason":"missing"})
                for k in b.keys()-a.keys():diffs.append({"path":str(p+(k,)),"reason":"extra"})
                for k in a.keys() & b.keys():walk(a[k],b[k],p+(k,))
            elif isinstance(a,(list,tuple)):
                if len(a)!=len(b):diffs.append({"path":str(p),"reason":"length"})
                else:
                    for i,(x,y) in enumerate(zip(a,b)):walk(x,y,p+(i,))
            elif data_sha256(a)!=data_sha256(b):
                diffs.append({"path":str(p),"reason":"data"})
        walk(anchor,state)
    print(json.dumps({"device":dev,"same_initial_digest":match,"initial_differences":diffs[:20]}),flush=True)
    records=[]
    for i in range(8):
        f,v=step()
        # Copy receipts immediately rather than retaining live aliases.
        r=f.spikes_by_zone.detach().cpu().numpy().copy()!=0
        record={"tick":int(f.tick_id),"raster":r,"features":v.cpu().numpy().copy(),
                "voltage":np.stack([col.pyr.v_s.detach().cpu().numpy().copy() for col in c.moe_cortex.columns]),
                "atp":c.chemistry.zone_atp.detach().cpu().numpy().copy()}
        records.append(record)
    c.to("cpu")
    c.load_runtime_state(anchor,remove_missing_attributes=True)
    restored=data_sha256(c.export_runtime_state())==digest
    print(json.dumps({"device":dev,"restored":restored}),flush=True)
    assert restored
    return records,match
cpu,cpu_match=run_path("cpu")
gpu,gpu_match=run_path("cuda")
for a,b in zip(cpu,gpu):
    print(json.dumps({"tick":a["tick"],"initial_digest_matched":cpu_match and gpu_match,
          "raster_diff":int(np.count_nonzero(a["raster"]!=b["raster"])),
          "raster_cells":int(a["raster"].size),"cpu_spikes":int(a["raster"].sum()),"gpu_spikes":int(b["raster"].sum()),
          "feature_max_abs":float(np.max(np.abs(a["features"]-b["features"]))),
          "voltage_max_abs":float(np.max(np.abs(a["voltage"]-b["voltage"]))),
          "atp_max_abs":float(np.max(np.abs(a["atp"]-b["atp"])))}),flush=True)
