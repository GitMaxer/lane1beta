"""Predeclared native substrate sensitivity experiment; no master/checkpoint."""
import copy, gc, hashlib, inspect, json, os, random, statistics, sys, textwrap, time
from pathlib import Path
import numpy as np, psutil, torch
sys.path.insert(0,"tests")
from test_v19_spiking_language import tiny_core
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.son_reflection import SONReflectiveColumn
from ziwago.organism.physiology import OrganismPhysiology
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import _native_ranked_indices
import ziwago.cortex.column as cm
z,w,seed,stim,n=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5])
torch.set_num_threads(min(2,len(os.sched_getaffinity(0))))
random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.cuda.set_per_process_memory_fraction(.60)
c=tiny_core()
cfg=copy.deepcopy(c.life.cfg);cfg.ticks_per_token=1
del c.life
c.seed=seed;c.collect_telemetry=False
c.moe_cortex=SparselyGatedCorticalMoE(z,w,64,seed=seed,collect_telemetry=False)
c.son_column=SONReflectiveColumn(w,z,64,seed=seed)
c.chemistry=OrganismPhysiology(z)
c.spiking_language_loop=CoincidenceLanguageLoop(c.moe_cortex,seed=seed+1,collect_telemetry=False)
ids=list(range(256))
c.spiking_language_loop.ensure_tokens(ids)
c.enable_integrated_organism(cfg)
for col in c.moe_cortex.columns:
    col.pyr.cfg.stochastic=False;col.pyr.cfg.c_m=.1;col.pyr.cfg.refractory=0
    col.w_ff.w_slow.fill_(2.);col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False
c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
# Materialize the lazily created device-owned field once on the same live owner.
c.to("cuda").to("cpu")
g=torch.Generator().manual_seed(seed+500)
# Predeclare stimulus and route schedules before seeing any output.
inputs=[]
for t in range(n+4):
    if stim=="constant":x=torch.full((64,),3.);routes=[0,1]
    elif stim=="varied":
        # Alternating amplitudes and a deterministic sparse vector; explicit pair changes
        # test the native sleeping/wake paths without conflating routing decisions.
        amplitude=(.3,1.5,3.,.75)[(t//3)%4]
        x=(torch.rand(64,generator=g)*2*amplitude)
        first=(t//4)%z;routes=[first,(first+1)%z]
    else: raise ValueError(stim)
    inputs.append((x,routes))
def step(i,dev):
    x,routes=inputs[i]
    out=c.life.present(c,x.to(dev),plastic_override=False,hippocampal_learning_override=False,route_lock_ids=routes)
    out.language_onset=(i%8==0)
    loop=c.spiking_language_loop
    scores=loop.predict(out,loop.token_ids)
    assert len(out.zone_event_frames)==1 and torch.isfinite(scores).all()
    f=out.zone_event_frames[0]
    event=bool(loop.last_spike_nonzero)
    return f,scores,event
for t in range(4):step(t,"cpu")
anchor=c.export_runtime_state()
digest=data_sha256(anchor);projector=data_sha256(c.spiking_language_loop.w_projector)
original=cm.CorticalColumn.step
src=textwrap.dedent(inspect.getsource(original));needle="topk_indices = pyr_s.topk(k, dim=1).indices"
assert src.count(needle)==1
src=src.replace(needle,"topk_indices = _select_pv(pyr_s,k)")
mode="legacy"
def select(spikes,k):
    if mode=="legacy":return spikes.topk(k,dim=1).indices
    if mode=="cpu_oracle":return spikes.detach().cpu().topk(k,dim=1).indices.to(spikes.device)
    if mode=="stable":return torch.argsort(spikes,dim=1,descending=True,stable=True)[:,:k]
    raise ValueError(mode)
globs=dict(vars(cm));globs["_select_pv"]=select
exec(compile(src,"<disposable-sweep>","exec"),globs)
def path(label,dev,policy):
    global mode
    mode=policy;c.to(dev)
    assert data_sha256(c.export_runtime_state())==digest,f"{label} common anchor mismatch"
    assert data_sha256(c.spiking_language_loop.w_projector)==projector
    frames=[];logits=[];events=[];ticks=[]
    if dev=="cuda":torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for i in range(4,n+4):
        f,scores,event=step(i,dev)
        # Exact materialized copies at the tick boundary.
        frames.append(f.spikes_by_zone.detach().cpu().numpy().copy()!=0)
        logits.append(scores.detach().cpu().numpy().copy())
        events.append(event);ticks.append(int(f.tick_id))
    if dev=="cuda":torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()/2**20 if dev=="cuda" else None
    assert data_sha256(c.spiking_language_loop.w_projector)==projector
    c.to("cpu");c.load_runtime_state(anchor,remove_missing_attributes=True,_transactional=False)
    restored=data_sha256(c.export_runtime_state())==digest
    assert restored,f"{label} strict rollback mismatch"
    output={"label":label,"device":dev,"policy":policy,"exact_restore":restored,
            "anchor_verified":True,"projector_unchanged":True,"ticks":ticks,
            "eventful_count":sum(events),"spike_total":int(np.count_nonzero(frames)),
            "seconds_including_receipt_copy":elapsed,"peak_allocated_mib":peak}
    print(json.dumps({"arm":output}),flush=True)
    return {"raster":np.stack(frames),"logits":np.stack(logits),"events":events,"ticks":ticks}
def evaluate(a,b,label):
    assert a["ticks"]==b["ticks"]
    rows=[];token_disagreements=0;event_disagreements=0;both_event=0;rank_disagree=0
    for i,tick in enumerate(a["ticks"]):
        lhs,rhs=a["logits"][i],b["logits"][i]
        ra=np.argsort(-lhs,kind="stable");rb=np.argsort(-rhs,kind="stable")
        x,y=a["events"][i],b["events"][i];both_event+=int(x and y)
        wa=int(ra[0]) if x else None;wb=int(rb[0]) if y else None
        delta=float(np.max(np.abs(lhs-rhs)))
        margin_a=float(lhs[ra[0]]-lhs[ra[1]]) if x else None
        margin_b=float(rhs[rb[0]]-rhs[rb[1]]) if y else None
        raster_diff=int(np.count_nonzero(a["raster"][i]!=b["raster"][i]))
        token_disagreements+=int(x and y and wa!=wb)
        event_disagreements+=int(x!=y)
        rank_disagree+=int(x and y and not np.array_equal(ra,rb))
        rows.append({"tick":tick,"raster_diff":raster_diff,
                     "event_a":x,"event_b":y,"winner_a":wa,"winner_b":wb,
                     "margin_a":margin_a,"margin_b":margin_b,"max_abs_logit_shift":delta,
                     "rank_a_in_b":int(np.where(rb==ra[0])[0][0])+1 if x and y else None,
                     "margin_certificate":bool(margin_a>2*delta) if x and y else None})
    summary={"label":label,"ticks":len(rows),"both_eventful":both_event,"token_flips":token_disagreements,
             "event_gate_flips":event_disagreements,"rank_disagree_ticks":rank_disagree,
             "raster_diff_total":int(sum(x["raster_diff"] for x in rows)),"raster_cells":int(a["raster"].size),
             "first_raster_divergence":next((x["tick"] for x in rows if x["raster_diff"]),None),
             "first_token_flip":next((x["tick"] for x in rows if x["event_a"] and x["event_b"] and x["winner_a"]!=x["winner_b"]),None),
             "max_abs_logit_shift":max(r["max_abs_logit_shift"] for r in rows),
             "margin_certified_ticks":sum(r["margin_certificate"] is True for r in rows),
             "rows":rows}
    print(json.dumps({"comparison":summary}),flush=True)
print(json.dumps({"protocol":{"zones":z,"width":w,"neurons":z*w,"seed":seed,"stimulus":stim,
  "candidate_count":len(ids),"warmup_ticks":4,"test_ticks":n,"initial_digest":digest,
  "projector_digest":projector,"torch":torch.__version__,"gpu":torch.cuda.get_device_name(0)}}),flush=True)
cm.CorticalColumn.step=globs["step"]
try:
    cpu=path("legacy CPU","cpu","legacy")
    gpu=path("legacy CUDA","cuda","legacy")
    evaluate(cpu,gpu,"legacy_cpu_vs_cuda")
    oracle=path("CPU-choice CUDA","cuda","cpu_oracle")
    evaluate(cpu,oracle,"legacy_cpu_vs_cuda_cpu_choice")
    stable_cpu=path("stable CPU","cpu","stable")
    evaluate(cpu,stable_cpu,"legacy_cpu_vs_stable_cpu")
    stable_gpu=path("stable CUDA","cuda","stable")
    evaluate(stable_cpu,stable_gpu,"stable_cpu_vs_cuda")
finally:
    cm.CorticalColumn.step=original
