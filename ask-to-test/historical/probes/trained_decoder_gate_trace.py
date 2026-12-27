"""One disposable real Flat/Coincidence SLL supervised synthetic decoder pilot."""
import copy,inspect,json,math,os,random,sys,textwrap,time
import numpy as np,torch
sys.path.insert(0,"tests")
from test_v19_spiking_language import tiny_core
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.son_reflection import SONReflectiveColumn
from ziwago.organism.physiology import OrganismPhysiology
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.local_projector import LocalProjector
from ziwago.organism.trainer_handoff import data_sha256
import ziwago.cortex.column as cm
z,w,seed=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
cpu_only=len(sys.argv)>4 and sys.argv[4]=="cpu_only"
torch.set_num_threads(min(2,len(os.sched_getaffinity(0))))
random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
if not cpu_only:
    torch.cuda.manual_seed_all(seed);torch.cuda.set_per_process_memory_fraction(.60)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
c=tiny_core();cfg=copy.deepcopy(c.life.cfg);cfg.ticks_per_token=1
del c.life
c.seed=seed;c.collect_telemetry=False
c.moe_cortex=SparselyGatedCorticalMoE(z,w,64,seed=seed,collect_telemetry=False)
c.son_column=SONReflectiveColumn(w,z,64,seed=seed)
c.chemistry=OrganismPhysiology(z)
c.spiking_language_loop=CoincidenceLanguageLoop(c.moe_cortex,seed=seed+1,collect_telemetry=False)
loop=c.spiking_language_loop
ids=list(range(16));loop.ensure_tokens(ids)
c.enable_integrated_organism(cfg)
for col in c.moe_cortex.columns:
    col.pyr.cfg.stochastic=False;col.pyr.cfg.c_m=.1;col.pyr.cfg.refractory=0
    col.w_ff.w_slow.fill_(2.);col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False
if not cpu_only:c.to("cuda").to("cpu")
else:c.to("cpu")
# 8 overlapping class pairs. A shared 4-input signal plus a distinct 2-input
# subpattern; labels defined *before* capturing any native event.
prototypes=[]
for label in ids:
    x=torch.full((64,),.25)
    pair=label//2
    x[pair*4:(pair+1)*4]=3.0
    start=32+label*2;x[start:start+2]=1.7
    prototypes.append(x)
def episodes(split,number):
    # Independent random generator for stimulus perturbations and order.
    # Shared prototypes intentional; test instances are unseen.
    rng=torch.Generator().manual_seed(seed+ (10000 if split=="train" else 20000))
    result=[]
    for ep in range(number):
        order=torch.randperm(32,generator=rng)%16
        seq=[]
        for i,k in enumerate(order.tolist()):
            scale=float(.80+.4*torch.rand((),generator=rng))
            noise=torch.rand(64,generator=rng)*.20
            inp=(prototypes[k]*scale+noise).contiguous()
            seq.append((inp,k,i%8==0))
        result.append(seq)
    return result
train=episodes("train",4);heldout=episodes("heldout",2)
# Prove no exact stimulus instance crosses split.
train_sha={data_sha256(a) for ep in train for a,_,_ in ep}
heldout_sha={data_sha256(a) for ep in heldout for a,_,_ in ep}
assert len(train_sha)==128 and len(heldout_sha)==64 and not (train_sha&heldout_sha)
def step(x,onset,dev):
    out=c.life.present(c,x.to(dev),plastic_override=False,hippocampal_learning_override=False,route_lock_ids=[0,1])
    out.language_onset=onset
    scores=loop.predict(out,loop.token_ids)
    assert len(out.zone_event_frames)==1 and torch.isfinite(scores).all()
    return out.zone_event_frames[0],scores,bool(loop.last_spike_nonzero)
for t in range(4):step(torch.full((64,),3.),t==0,"cpu")
base=c.export_runtime_state();base_sha=data_sha256(base)
initial_w=loop.w_projector.detach().clone();initial_w_sha=data_sha256(initial_w)
acc=LocalProjector(loop.d_features,ids,ridge=.1,device="cpu")
train_features=[];train_labels=[];train_eventless=0
for ep in train:
    for x,label,onset in ep:
        _,_,event=step(x,onset,"cpu")
        if acc.observe(loop,label):
            train_features.append(loop.last_features.detach().clone());train_labels.append(label)
        else:train_eventless+=1
    # Training consumed observed physiology, but its dynamic history is not
    # carried into the evaluation anchor. The accumulator is separate.
    c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
    assert data_sha256(c.export_runtime_state())==base_sha
    assert data_sha256(loop.w_projector)==initial_w_sha
assert sum(acc.counts).item()==len(train_features)
support=acc.counts.tolist()
print(json.dumps({"protocol":{"zones":z,"width":w,"neurons":z*w,"seed":seed,"class_count":16,"train_episodes":4,"heldout_episodes":2,"train_attempts":128,"heldout_attempts":64,"ridge":.1,"train_eventful":len(train_features),"train_eventless":train_eventless,"support":support,"no_exact_stimulus_overlap":True}}),flush=True)
# Native LocalProjector fit, only W. No held-out labels or samples supplied.
acc.commit(loop)
trained_w=loop.w_projector.detach().clone();trained_w_sha=data_sha256(trained_w)
assert trained_w_sha!=initial_w_sha
assert torch.isfinite(trained_w).all()
X=loop.decoder_input(torch.stack(train_features)); y=torch.tensor(train_labels)
def stat(scores, labels):
    return {"correct":int((scores.argmax(dim=1)==labels).sum()),"n":len(labels),
            "mean_nll":float(torch.nn.functional.cross_entropy(scores,labels))}
print(json.dumps({"fit":{"initial_w_sha":initial_w_sha,"trained_w_sha":trained_w_sha,
                         "train_initial":stat(X@initial_w,y),"train_trained":stat(X@trained_w,y)}}),flush=True)
anchor=c.export_runtime_state();anchor_sha=data_sha256(anchor)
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
exec(compile(src,"<disposable-pv-learned-probe>","exec"),globs)

def path(label,dev,policy):
    global mode
    mode=policy
    records=[]
    restores=[]
    peak=0
    start=time.perf_counter()
    for ep_i,ep in enumerate(heldout):
        c.to(dev);assert data_sha256(c.export_runtime_state())==anchor_sha
        assert data_sha256(loop.w_projector)==trained_w_sha
        init=initial_w.to(dev)
        if dev=="cuda":torch.cuda.reset_peak_memory_stats()
        for i,(x,target,onset) in enumerate(ep):
            f,scores,event=step(x,onset,dev)
            # Counterfactual untrained readout on the *same actual native feature*,
            # since W is passive in this fixed-input open-loop trajectory.
            print(json.dumps({"gate_trace":{"policy":policy,"episode":ep_i,"position":i,"tick":int(f.tick_id),"target":target,"event":event,"zonal_count":int(loop.last_zonal_spike_count),"mesh_winner_count":int(loop.last_mesh_winner_count),"raster_nonzero":int(torch.count_nonzero(f.spikes_by_zone))}}),flush=True)
            before_score=loop.decoder_input(loop.last_features)@init
            assert torch.isfinite(before_score).all()
            records.append({"position":i,"episode":ep_i,"tick":int(f.tick_id),"target":target,
                "raster":f.spikes_by_zone.detach().cpu().numpy().copy()!=0,"event":event,
                "trained":scores.detach().cpu().numpy().copy(),"untrained":before_score.detach().cpu().numpy().copy()})
        if dev=="cuda":peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
        assert data_sha256(loop.w_projector)==trained_w_sha
        c.to("cpu");c.load_runtime_state(anchor,remove_missing_attributes=True,_transactional=False)
        restored=data_sha256(c.export_runtime_state())==anchor_sha
        restores.append(restored);assert restored
    n=sum(r["event"] for r in records)
    metrics={}
    for readout in ("trained","untrained"):
        obs=[r for r in records if r["event"]]
        s=torch.from_numpy(np.stack([r[readout] for r in obs]));y=torch.tensor([r["target"] for r in obs])
        metrics[readout]={**stat(s,y),"attempted":len(records),"eventless":len(records)-n}
    print(json.dumps({"arm":{"name":label,"device":dev,"policy":policy,"anchor_verified":True,"exact_restores":restores,
                          "projector_unchanged":True,"metrics":metrics,"peak_allocated_mib":peak if dev=="cuda" else None,
                          "seconds":time.perf_counter()-start}}),flush=True)
    return records

def compare(a,b,label):
    assert [(r["episode"],r["position"],r["target"]) for r in a]==[(r["episode"],r["position"],r["target"]) for r in b]
    rows=[];both=0;event_flip=0;spike_diff=0;total=0
    metrics={m:{"token_flips":0,"max_abs_logit_shift":0.0,"margin_certified":0,"correctness_flips":0} for m in ("trained","untrained")}
    for x,y in zip(a,b):
        both_event=x["event"] and y["event"];both+=int(both_event);event_flip+=int(x["event"]!=y["event"])
        diff=int(np.count_nonzero(x["raster"]!=y["raster"]));spike_diff+=diff;total+=x["raster"].size
        row={"episode":x["episode"],"position":x["position"],"tick":x["tick"],"target":x["target"],
             "event_a":x["event"],"event_b":y["event"],"raster_diff":diff}
        for readout,m in metrics.items():
            v,u=x[readout],y[readout];ra=np.argsort(-v,kind="stable");rb=np.argsort(-u,kind="stable")
            wa=int(ra[0]) if x["event"] else None;wb=int(rb[0]) if y["event"] else None
            delta=float(np.max(np.abs(v-u)))
            ma=float(v[ra[0]]-v[ra[1]]) if x["event"] else None
            mb=float(u[rb[0]]-u[rb[1]]) if y["event"] else None
            m["token_flips"]+=int(both_event and wa!=wb)
            m["correctness_flips"]+=int(both_event and ((wa==x["target"])!=(wb==x["target"])))
            m["max_abs_logit_shift"]=max(m["max_abs_logit_shift"],delta)
            m["margin_certified"]+=int(both_event and ma>2*delta)
            row[readout]=[wa,wb,ma,mb,delta]
        rows.append(row)
    print(json.dumps({"comparison":{"label":label,"attempted":len(rows),"both_eventful":both,"event_gate_flips":event_flip,
      "raster_diff":spike_diff,"raster_cells":total,**metrics,"rows":rows}},separators=(',',':')),flush=True)
cm.CorticalColumn.step=globs["step"]
try:
    cpu=path("legacy CPU","cpu","legacy")
    if not cpu_only:
        gpu=path("legacy CUDA","cuda","legacy")
        compare(cpu,gpu,"legacy_cpu_vs_cuda")
        oracle=path("CPU-choice CUDA","cuda","cpu_oracle")
        compare(cpu,oracle,"legacy_cpu_vs_cuda_cpu_choice")
    stable_cpu=path("stable CPU","cpu","stable")
    compare(cpu,stable_cpu,"legacy_cpu_vs_stable_cpu")
    if not cpu_only:
        stable_gpu=path("stable CUDA","cuda","stable")
        compare(stable_cpu,stable_gpu,"stable_cpu_vs_cuda")
finally:cm.CorticalColumn.step=original
