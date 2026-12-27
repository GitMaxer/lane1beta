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
VOCAB=sys.argv[1] if len(sys.argv)>1 else "three"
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
c.spiking_language_loop.ensure_tokens([7,9,31] if VOCAB=="three" else list(range(16))+[31])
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
    loop=c.spiking_language_loop
    scores=loop.predict(out,loop.token_ids)
    assert len(out.zone_event_frames)==1
    assert torch.isfinite(scores).all()
    return out.zone_event_frames[0],scores.detach().clone()
def hash_array(x):return hashlib.sha256(x.tobytes()).hexdigest()


import textwrap,inspect
from ziwago.organism.flat import _native_ranked_indices
import ziwago.cortex.column as cm
# Native full vocabulary is registered by the project's initialization path.
# The token weights are frozen across all arms, and are not trained speech.
ids=list(c.spiking_language_loop.token_ids)
def labels(token):return c.decode_token(int(token)) if token is not None else None
for i in range(4):step()
sync()
anchor=c.export_runtime_state()
digest=data_sha256(anchor)
weight_digest=data_sha256(c.spiking_language_loop.w_projector)
print(json.dumps({"vocabulary_mode":VOCAB,"candidate_ids":ids,"candidate_labels":[labels(t) for t in ids],
                  "weight_digest":weight_digest,"fixture_note":"native initialized but untrained columns; no real corpus"}),flush=True)
original=cm.CorticalColumn.step
source=textwrap.dedent(inspect.getsource(original));needle="topk_indices = pyr_s.topk(k, dim=1).indices"
assert source.count(needle)==1
source=source.replace(needle,"topk_indices = _select_pv(pyr_s,k)")
mode="legacy"
def select(spikes,k):
    if mode=="legacy":return spikes.topk(k,dim=1).indices
    if mode=="cpu_oracle":return spikes.detach().cpu().topk(k,dim=1).indices.to(spikes.device)
    if mode=="stable":return torch.argsort(spikes,dim=1,descending=True,stable=True)[:,:k]
    raise ValueError(mode)
globs=dict(vars(cm));globs["_select_pv"]=select
exec(compile(source,"<disposable-pv-token-probe>","exec"),globs)
def path(label,device,method,n=8):
    global mode,dev,inp
    mode=method;dev=device
    c.to(dev);inp=torch.full((64,),3.,device=dev)
    assert data_sha256(c.export_runtime_state())==digest
    assert data_sha256(c.spiking_language_loop.w_projector)==weight_digest
    records=[]
    for i in range(n):
        f,scores=step()
        event=bool(c.spiking_language_loop.last_spike_nonzero)
        # Production single-path selection: no committed decision when eventless.
        order=_native_ranked_indices(scores,len(ids)) if event else []
        winner=ids[order[0]] if event else None
        row={"tick":int(f.tick_id),"spikes":int(f.spikes_by_zone.count_nonzero()),
             "mesh_event":event,"logits":scores.cpu().tolist(),
             "ranked_token_ids":[ids[j] for j in order],
             "greedy_token":winner,"greedy_label":labels(winner),
             "margin":float(scores[order[0]]-scores[order[1]]) if len(order)>1 else None}
        records.append(row)
    assert data_sha256(c.spiking_language_loop.w_projector)==weight_digest
    c.to("cpu");c.load_runtime_state(anchor,remove_missing_attributes=True)
    restored=data_sha256(c.export_runtime_state())==digest
    print(json.dumps({"path":label,"policy":method,"device":device,"anchor_match":True,"strict_restore":restored,
                     "projector_unchanged":True,"steps":records}),flush=True)
    assert restored
    return records
def compare(a,b,label):
    discrepancies=[]
    for x,y in zip(a,b):
        if x["greedy_token"]!=y["greedy_token"]:
            discrepancies.append({"tick":x["tick"],"cpu_decision":x["greedy_token"],"other_decision":y["greedy_token"],
                                  "cpu_label":x["greedy_label"],"other_label":y["greedy_label"],
                                  "cpu_margin":x["margin"],"other_margin":y["margin"]})
    print(json.dumps({"comparison":label,"max_abs_logit_difference":max(float(np.max(np.abs(np.asarray(x["logits"])-np.asarray(y["logits"])))) for x,y in zip(a,b)),
                     "token_or_event_difference_count":len(discrepancies),"discrepancies":discrepancies}),flush=True)
cm.CorticalColumn.step=globs["step"]
try:
    cpu=path("original CPU","cpu","legacy");gpu=path("original CUDA","cuda","legacy")
    oracle=path("CUDA CPU-choice PV","cuda","cpu_oracle")
    stable_cpu=path("stable PV CPU","cpu","stable");stable_gpu=path("stable PV CUDA","cuda","stable")
    compare(cpu,gpu,"legacy_cpu_vs_cuda")
    compare(cpu,oracle,"legacy_cpu_vs_cuda_cpu_choice")
    compare(stable_cpu,stable_gpu,"stable_cpu_vs_cuda")
    compare(cpu,stable_cpu,"legacy_cpu_vs_stable_cpu")
finally:
    cm.CorticalColumn.step=original

# Additional public generation entrypoint is kept separate from the open-loop
# causal probe: predeclared synthetic prompt, actual beam/greedy decisions,
# no injection of a token or event. It can fail on the diagnostic fixture.
if VOCAB=="seventeen":
    for t in ids:
        c.dendritic_plateau_readout._ensure_token_col(t)
    c._neuromod_reference=dict(c._raw_neuromod_gains())
    c.online_learning_enabled=False;c.dialogue_writes_enabled=False
    public_anchor=c.export_runtime_state()
    public_digest=data_sha256(public_anchor)
    prompt="What sensory signals?"
    cm.CorticalColumn.step=globs["step"]
    try:
        for device,method,label in (("cpu","legacy","public_cpu"),("cuda","legacy","public_cuda"),("cuda","cpu_oracle","public_cuda_cpu_choice")):
            dev=device;mode=method;c.to(dev)
            match=data_sha256(c.export_runtime_state())==public_digest
            try:
                assert match
                response=c.pure_neural_generate_response(prompt,max_tokens=8,beam_width=1,branch_factor=1,release_adaptation=False)
                print(json.dumps({"generation":label,"prompt":prompt,"initial_match":match,
                  "selected":response.get("selected_decoder_decision_token_ids"),
                  "finish_reason":response.get("generation_finish_reason"),
                  "response":response.get("response"),"route":response.get("generation_route")},default=str),flush=True)
            except Exception as e:
                print(json.dumps({"generation":label,"initial_match":match,"error":type(e).__name__+": "+str(e)[:1000]}),flush=True)
            finally:
                c.to("cpu");c.load_runtime_state(public_anchor,remove_missing_attributes=True)
                restored=data_sha256(c.export_runtime_state())==public_digest
                print(json.dumps({"generation_restore":label,"exact":restored}),flush=True)
                assert restored
    finally:cm.CorticalColumn.step=original
