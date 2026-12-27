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


import inspect,textwrap
import ziwago.cortex.column as cm
from ziwago.core.neuron import USNeuronPool

# First create the identical canonical warmed anchor with original, untouched code.
for i in range(4):step()
sync()
anchor=c.export_runtime_state()
digest=data_sha256(anchor)
original_column=cm.CorticalColumn.step
original_neuron=USNeuronPool.step
source=textwrap.dedent(inspect.getsource(original_column))
needle="topk_indices = pyr_s.topk(k, dim=1).indices"
assert source.count(needle)==1
source=source.replace(needle,"topk_indices = _pv_probe_select(self, pyr_s, k)")
selection_log={}
neuron_log={}
mode="legacy"
def to_np(a):return a.detach().cpu().numpy().copy()
def probe_select(column,spikes,k):
    tick=int(c.moe_cortex.global_clock_tick)
    name=column.pyr.name
    if mode=="legacy":
        idx=spikes.topk(k,dim=1).indices
    elif mode=="cpu_oracle":
        idx=spikes.detach().cpu().topk(k,dim=1).indices.to(spikes.device)
    elif mode=="stable":
        idx=torch.argsort(spikes,dim=1,descending=True,stable=True)[:,:k]
    else: raise ValueError(mode)
    mask=torch.zeros_like(spikes,dtype=torch.bool).scatter_(1,idx,True)
    selection_log[(tick,name)]={"prior":to_np(spikes),"spared":to_np(mask),"k":int(k)}
    return idx
globs=dict(vars(cm));globs["_pv_probe_select"]=probe_select
exec(compile(source,"<disposable-pv-selection-probe>","exec"),globs)
instrumented_column=globs["step"]
def neuron_probe(self,*args,**kwargs):
    tick=int(c.moe_cortex.global_clock_tick)
    # Capture genuine operation inputs at the exact neuron step boundary.
    before={"v_s":to_np(self.v_s),"refr":to_np(self.refr),
        "g_ampa":to_np(args[0]),"g_nmda":to_np(args[1]),"g_gaba":to_np(args[2])}
    out=original_neuron(self,*args,**kwargs)
    before.update({"pre_reset":to_np(out.v_s_pre_reset),"theta":to_np(out.theta_eff),
        "spikes":to_np(out.s),"post_reset":to_np(out.v_s)})
    neuron_log[(tick,self.name)]=before
    return out

def path(label,device,method,n=8):
    global dev,inp,mode,selection_log,neuron_log
    dev=device; mode=method
    c.to(dev);inp=torch.full((64,),3.,device=dev)
    match=data_sha256(c.export_runtime_state())==digest
    assert match, f"{label} initial state changed"
    selection_log={};neuron_log={};frames={}
    for i in range(n):
        f,v=step()
        frames[int(f.tick_id)]={"spikes":to_np(f.spikes_by_zone)!=0,"features":to_np(v)}
    selection=selection_log;neurons=neuron_log
    c.to("cpu");c.load_runtime_state(anchor,remove_missing_attributes=True)
    restored=data_sha256(c.export_runtime_state())==digest
    print(json.dumps({"path":label,"device":device,"policy":method,"initial_match":match,"restored":restored,
                      "ticks":n,"spike_counts":[int(f["spikes"].sum()) for f in frames.values()]}),flush=True)
    assert restored
    return {"frames":frames,"selection":selection,"neurons":neurons}

def maxdiff(a,b):return float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)))) if a.size else 0.
def compare(a,b,label):
    rows=[]
    for tick in sorted(a["frames"]):
        aa,bb=a["frames"][tick],b["frames"][tick]
        row={"comparison":label,"frame_tick":tick,"raster_differences":int(np.count_nonzero(aa["spikes"]!=bb["spikes"])),
            "raster_cells":int(aa["spikes"].size),"feature_max_abs":maxdiff(aa["features"],bb["features"]),"zones":[]}
        # Tick clock is already incremented by the MoE prior to entering column.step.
        keys=[key for key in a["selection"] if key[0]==tick]
        if not keys:keys=[key for key in a["selection"] if key[0]==tick-1]
        for key in keys:
            if key not in b["selection"] or key not in a["neurons"] or key not in b["neurons"]:
                row["zones"].append({"key":key,"missing":True});continue
            u,v=a["selection"][key],b["selection"][key]
            x,y=a["neurons"][key],b["neurons"][key]
            margin_x=x["pre_reset"]-x["theta"];margin_y=y["pre_reset"]-y["theta"]
            changed=u["spared"]!=v["spared"]
            row["zones"].append({"zone":key[1],"k":u["k"],
                "prior_raster_differences":int(np.count_nonzero(u["prior"]!=v["prior"])),
                "prior_spikes_cpu":int(np.count_nonzero(u["prior"])),"prior_spikes_other":int(np.count_nonzero(v["prior"])),
                "spared_mask_differences":int(changed.sum()),
                "spared_changes_on_equal_prior_values":int((changed&(u["prior"]==v["prior"])).sum()),
                "spared_changes_on_equal_zero":int((changed&(u["prior"]==0)&(v["prior"]==0)).sum()),
                "gaba_max_abs":maxdiff(x["g_gaba"],y["g_gaba"]),
                "ampa_max_abs":maxdiff(x["g_ampa"],y["g_ampa"]),
                "nmda_max_abs":maxdiff(x["g_nmda"],y["g_nmda"]),
                "pre_reset_max_abs":maxdiff(x["pre_reset"],y["pre_reset"]),
                "theta_max_abs":maxdiff(x["theta"],y["theta"]),
                "comparator_sign_differences":int(np.count_nonzero((margin_x>0)!=(margin_y>0))),
                "actual_spike_differences":int(np.count_nonzero(x["spikes"]!=y["spikes"])),
                "refr_differences":int(np.count_nonzero(x["refr"]!=y["refr"]))})
        rows.append(row)
        print(json.dumps(row),flush=True)
    print(json.dumps({"summary":label,"raster_differences":sum(r["raster_differences"] for r in rows),
        "first_raster_divergence":next((r["frame_tick"] for r in rows if r["raster_differences"]),None),
        "feature_max_abs":max(r["feature_max_abs"] for r in rows)}),flush=True)

cm.CorticalColumn.step=instrumented_column
USNeuronPool.step=neuron_probe
try:
    cpu=path("original CPU","cpu","legacy")
    gpu=path("original CUDA","cuda","legacy")
    oracle=path("CUDA with exact CPU topk choice","cuda","cpu_oracle")
    stable_cpu=path("stable tie CPU","cpu","stable")
    stable_gpu=path("stable tie CUDA","cuda","stable")
    compare(cpu,gpu,"legacy_cpu_vs_cuda")
    compare(cpu,oracle,"legacy_cpu_vs_cuda_cpu_choice")
    compare(stable_cpu,stable_gpu,"stable_cpu_vs_cuda")
    compare(cpu,stable_cpu,"legacy_cpu_vs_stable_cpu_semantic_change")
finally:
    cm.CorticalColumn.step=original_column
    USNeuronPool.step=original_neuron
