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
regime=sys.argv[5]
params={
 "forced":(.1,0,2.,False),
 "ref2":(.1,2,2.,False),
 "cm1":(1.,0,2.,False),
 "cm1ref2":(1.,2,2.,False),
 "lower_ff":(1.,2,.5,False),
 "stock_deterministic":(1.,2,None,False),
 "stock":(1.,2,None,True)}
cmass,ref,weight,stoch=params[regime]
for col in c.moe_cortex.columns:
    col.pyr.cfg.stochastic=stoch;col.pyr.cfg.c_m=cmass;col.pyr.cfg.refractory=ref
    if weight is not None:
        col.w_ff.w_slow.fill_(weight);col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False
print(json.dumps({"physiology_regime":{"name":regime,"cm":cmass,"refractory":ref,"ff_weight_override":weight,"stochastic":stoch,
      "actual_ff_mean":float(c.moe_cortex.columns[0].w_ff.w_slow.mean()),"actual_ff_mask_fraction":float(c.moe_cortex.columns[0].w_ff.mask.float().mean()),
      "fixed_route":[0,1],"ticks_per_token":1}}),flush=True)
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
    rng=torch.Generator().manual_seed(seed+ (10000 if split=="train" else 60000))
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
train=episodes("train",4);heldout=episodes("heldout",4)
# Prove no exact stimulus instance crosses split.
train_sha={data_sha256(a) for ep in train for a,_,_ in ep}
heldout_sha={data_sha256(a) for ep in heldout for a,_,_ in ep}
assert len(train_sha)==128 and len(heldout_sha)==128 and not (train_sha&heldout_sha)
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
print(json.dumps({"protocol":{"zones":z,"width":w,"neurons":z*w,"seed":seed,"class_count":16,"train_episodes":4,"heldout_episodes":4,"train_attempts":128,"heldout_attempts":128,"ridge":.1,"train_eventful":len(train_features),"train_eventless":train_eventless,"support":support,"no_exact_stimulus_overlap":True}}),flush=True)
# Native LocalProjector fit, only W. No held-out labels or samples supplied.
fit_available=all(s>0 for s in support)
if fit_available:
    acc.commit(loop)
    trained_w=loop.w_projector.detach().clone();trained_w_sha=data_sha256(trained_w)
    assert trained_w_sha!=initial_w_sha and torch.isfinite(trained_w).all()
    X=loop.decoder_input(torch.stack(train_features));y=torch.tensor(train_labels)
    print(json.dumps({"fit":{"available":True,"correct":int(((X@trained_w).argmax(1)==y).sum()),"n":len(y),"trained_w_sha":trained_w_sha}}),flush=True)
else:
    trained_w=initial_w;trained_w_sha=initial_w_sha
    print(json.dumps({"fit":{"available":False,"reason":"missing native event support, no decoder training attempted","support":support}}),flush=True)
anchor=c.export_runtime_state();anchor_sha=data_sha256(anchor)

original=cm.CorticalColumn.step
src=textwrap.dedent(inspect.getsource(original));needle="topk_indices = pyr_s.topk(k, dim=1).indices"
assert src.count(needle)==1
src=src.replace(needle,"topk_indices = _select_pv(self,pyr_s,k)")
mode="legacy"
perms={col.pyr.name:torch.randperm(w,generator=torch.Generator().manual_seed(seed+50000+i)) for i,col in enumerate(c.moe_cortex.columns)}
def select(col,spikes,k):
    if mode=="legacy":return spikes.topk(k,dim=1).indices
    if mode=="stable":return torch.argsort(spikes,dim=1,descending=True,stable=True)[:,:k]
    if mode=="rotate":
        order=torch.roll(perms[col.pyr.name],int(c.moe_cortex.global_clock_tick)%w)
        return order[torch.argsort(spikes.index_select(1,order),dim=1,descending=True,stable=True)[:,:k]]
    raise ValueError(mode)
globs=dict(vars(cm));globs["_select_pv"]=select
exec(compile(src,"<native-gate-retry>", "exec"),globs)
cm.CorticalColumn.step=globs["step"]
restore_count=0
def restore(state,sha):
    global restore_count
    c.load_runtime_state(state,remove_missing_attributes=True,_transactional=False)
    assert data_sha256(c.export_runtime_state())==sha
    assert data_sha256(loop.w_projector)==trained_w_sha
    restore_count+=1
def event_tick(x,onset):
    f,s,e=step(x,onset,"cpu")
    return {"tick":int(f.tick_id),"event":e,"pred":int(s.argmax()) if e else None,
            "zonal":int(loop.last_zonal_spike_count),"mesh":int(loop.last_mesh_winner_count)}
def run_attempt(x,onset,kind,cap,forced=None):
    rows=[event_tick(x,onset)]
    for i in range(cap if forced is None else forced):
        if forced is None and rows[-1]["event"]:break
        u=x if kind=="repeat" else torch.zeros_like(x)
        rows.append(event_tick(u,False))
    return rows
def summary(rows):
    selected=next((x for x in rows if x["event"]),None)
    return dict(pred=selected["pred"] if selected else None,extra=len(rows)-1,event=bool(selected),first_event=rows[0]["event"],first_pred=rows[0]["pred"],ticks=rows)
def run_policy(policy,kind,cap,replay=None,local_probe=False):
    global mode
    mode=policy
    arr=[];local=[]
    for ep_i,ep in enumerate(heldout):
        assert data_sha256(c.export_runtime_state())==anchor_sha
        for i,(x,target,onset) in enumerate(ep):
            force=None if replay is None else replay[(ep_i,i)]
            rows=run_attempt(x,onset,kind,cap,force)
            arr.append(dict(episode=ep_i,position=i,target=target,**summary(rows)))
            if local_probe and not rows[0]["event"]:
                st=c.export_runtime_state();sha=data_sha256(st)
                for k in ("repeat","blank"):
                    extra=[]
                    for _ in range(2):
                        extra.append(event_tick(x if k=="repeat" else torch.zeros_like(x),False))
                        if extra[-1]["event"]:break
                    local.append(dict(episode=ep_i,position=i,target=target,kind=k,failed_initial=rows[0],**summary(extra)))
                    restore(st,sha)
        restore(anchor,anchor_sha)
    return arr,local
def stats(rows):
    return {"attempted":len(rows),"eventful":sum(r["event"] for r in rows),"correct":sum(r["pred"]==r["target"] for r in rows),
            "incorrect":sum(r["event"] and r["pred"]!=r["target"] for r in rows),"extra_ticks":sum(r["extra"] for r in rows),
            "first_event":sum(r["first_event"] for r in rows),"first_correct":sum(r["first_pred"]==r["target"] for r in rows),
            "correct_after_retry":sum(r["pred"]==r["target"] and not r["first_event"] for r in rows),
            "incorrect_after_retry":sum(r["event"] and r["pred"]!=r["target"] and not r["first_event"] for r in rows)}

# Inject native SCCO clearance AND native load-cost fields together into
# the actual MoE context consumed by the native column and load observer.
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE as MoE
orig_moe=MoE.step
override=False;requested_scale=1.;requested_cost=0.;basal_gain=1.
def moe_step(self,*args,**kwargs):
    if override:
        ctx=kwargs["organism_context"];assert ctx is not None
        assert float(ctx.get("scco_ca_scale",1.))==1.
        assert 1.<=requested_scale<=8.
        kwargs["organism_context"]={**ctx,"scco_ca_scale":float(requested_scale),"scco_ca_cost":float(requested_cost)}
        if basal_gain!=1.:kwargs["organism_context"]["scco_sleep_gains"]=tuple((basal_gain,1.) for _ in range(z))
    return orig_moe(self,*args,**kwargs)
MoE.step=moe_step
def choose(kind,ca,atp,last_fraction,quiet):
    if kind.startswith("fixed"):return float(kind[5:])
    if kind=="baseline":return 1.
    # Predeclared label-blind controller based on prior state; no training or
    # heldout outcomes choose the constants. Safety gate is not proof of safety.
    if atp<.70:return 1.
    if kind=="adapt_prop":
        if last_fraction>.30:return 1.
        return 1.+7.*max(0.,min(1.,(ca-5.5)/2.0))
    if kind=="adapt_quiet":
        return 8. if ca>=6.5 and quiet>=2 else 1.
    raise ValueError(kind)
def episode(seq,kind,cost,replay=None):
    global override,requested_scale,requested_cost,capture_pv
    rows=[];prev_fraction=0.;quiet=0
    assert data_sha256(c.export_runtime_state())==anchor_sha
    for i,(x,y,onset) in enumerate(seq):
        ca_before=max(float(c.moe_cortex.columns[j].pyr.ca.mean()) for j in (0,1))
        atp_before=min(float(c.chemistry.zone_atp[j]) for j in (0,1))
        s=choose(kind,ca_before,atp_before,prev_fraction,quiet) if replay is None else replay[i]
        # Never boost in non-awake phase; actual schedule recorded for comparison.
        if c.chemistry.phase!="awake":s=1.
        requested_scale=s;requested_cost=cost if s>1 else 0.
        override=True;capture_pv=True;pv_diag.clear();r=event_tick(x,onset);override=False;capture_pv=False
        for j in (0,1):
            ctx=c.moe_cortex.columns[j]._mod_ctx
            assert float(ctx["scco_ca_scale"])==s and float(ctx["scco_ca_cost"])==requested_cost
        post_ca=[float(c.moe_cortex.columns[j].pyr.ca.mean()) for j in (0,1)]
        peak_ca=[float(c.moe_cortex.columns[j].pyr.ca.max()) for j in (0,1)]
        removed=[float(c.moe_cortex.columns[j].pyr.last_scco_ca_removed) for j in (0,1)]
        atp_after=[float(c.chemistry.zone_atp[j]) for j in (0,1)]
        prev_fraction=r["zonal"]/(2*w)
        quiet=0 if r["event"] else quiet+1
        rows.append({"position":i,"target":y,**r,"scale":s,"pump_cost_coeff":requested_cost,
          "ca_before":ca_before,"post_ca":post_ca,"peak_ca":peak_ca,"atp_before":atp_before,"atp_after":atp_after,
          "removed_mean_per_column":removed,"pump_load_sum":sum(removed)*requested_cost,
          "observed_load":[float(c.life.previous_load[j]) for j in (0,1)],"phase":c.chemistry.phase,
          "firing_fraction":prev_fraction,"quiet_run":quiet,"pv":pv_diag.copy()})
    restore(anchor,anchor_sha)
    return rows
streams=[sum(heldout[:2],[]),sum(heldout[2:],[])]
def report_arm(name,kind,cost,replay=None):
    allrows=[episode(seq,kind,cost,None if replay is None else replay[i]) for i,seq in enumerate(streams)]
    rows=sum(allrows,[])
    v={"name":name,"kind":kind,"cost":cost,"attempted":len(rows),"correct":sum(x["pred"]==x["target"] for x in rows) if fit_available else None,"fit_available":fit_available,
     "eventful":sum(x["event"] for x in rows),"max_quiet":max(x["quiet_run"] for x in rows),
     "scale_mean":sum(x["scale"] for x in rows)/len(rows),"boost_ticks":sum(x["scale"]>1 for x in rows),
     "pump_removed":sum(sum(x["removed_mean_per_column"]) for x in rows),"pump_load":sum(x["pump_load_sum"] for x in rows),
     "mean_firing":sum(x["firing_fraction"] for x in rows)/len(rows),"peak_firing":max(x["firing_fraction"] for x in rows),
     "min_atp":min(min(x["atp_after"]) for x in rows),"peak_ca":max(max(x["peak_ca"]) for x in rows),
     "nonawake_ticks":sum(x["phase"]!="awake" for x in rows),"streams":allrows}
    print(json.dumps({"run":v}),flush=True)
    return allrows

# Only when preceding PYR raster is silent, add a small fraction of the
# already present decayed PV voltage state to the native PV conductance.
# Do not create spikes, alter the spared count, or bypass the mesh gate.
residual_gain=0.;normalize_trace=False;capture_pv=False;pv_diag={}
def pv_trace(col,pyr_s,drive,targets):
    raw=(drive@col.w_pv_in)*targets
    residual=(col.v_pv.unsqueeze(0)@col.w_pv_in)*targets
    mask=(pyr_s.sum(dim=1,keepdim=True)==0).to(raw.dtype)
    g=residual_gain
    if normalize_trace and bool(mask.any()):
        # Match approximately one conductance mean, cap gain so very small
        # decayed traces cannot be amplified without bound.
        g=min(.04,1./max(1e-9,float(residual.mean())))
    actual=raw+g*residual*mask
    if capture_pv:
        pv_diag[col.pyr.name]={"prior_spikes":int((pyr_s!=0).sum()),"raw_mean":float(raw.mean()),"residual_mean":float(residual.mean()),
            "gain":float(g),"actual_mean":float(actual.mean()),"residual_max":float(residual.max()),"actual_ge5":int((actual>=5).sum())}
    return actual
needle="g_pv = (pv_drive @ self.w_pv_in) * pv_targets"
assert src.count(needle)==1
pvs=src.replace(needle,"g_pv = _pv_trace(self,pyr_s,pv_drive,pv_targets)")
pg=dict(globs);pg["_pv_trace"]=pv_trace
exec(compile(pvs,"<native-pv-trace>","exec"),pg);cm.CorticalColumn.step=pg["step"]
def step_diag(x,y,onset,scale,cost):
    global override,requested_scale,requested_cost,capture_pv
    requested_scale=scale;requested_cost=cost if scale>1 else 0.
    override=True;capture_pv=True;pv_diag.clear()
    r=event_tick(x,onset)
    override=False;capture_pv=False
    return {"target":y,**r,"firing_fraction":r["zonal"]/(2*w),"pv":pv_diag.copy(),"ca":[float(c.moe_cortex.columns[j].pyr.ca.mean()) for j in (0,1)]}

try:
    mode="legacy"
    print(json.dumps({"transfer_protocol":{"holdout_rng_offset":60000,"continuous_ticks_per_stream":64,"streams":2,
        "regime":regime,"decoder_fit":"native baseline per physiology, no fit if a class has zero native event support",
        "note":"one native physical tick per input; forced two-zone route retained. No claim stock production checkpoint."}}),flush=True)
    for name,k,cost,rg,norm in (
        ("baseline","baseline",0.,0.,False),
        ("trace_only","baseline",0.,0.,True),
        ("fixed2","fixed2",.25,0.,False),("fixed2_norm","fixed2",.25,0.,True),
        ("prop_trace","adapt_prop",.25,.01,False)):
        residual_gain=rg;normalize_trace=norm
        report_arm(name,k,cost)
    print(json.dumps({"status":"complete","exact_restores":restore_count}),flush=True)
finally:MoE.step=orig_moe;cm.CorticalColumn.step=original
