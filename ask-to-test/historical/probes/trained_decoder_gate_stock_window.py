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
c=tiny_core();cfg=copy.deepcopy(c.life.cfg);cfg.ticks_per_token=4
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
      "fixed_route":[0,1],"ticks_per_token":4}}),flush=True)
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
    rng=torch.Generator().manual_seed(seed+ (10000 if split=="train" else 70000))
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
    assert len(out.zone_event_frames)==4 and torch.isfinite(scores).all()
    return out.zone_event_frames[-1],scores,bool(loop.last_spike_nonzero)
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

# Native 4-tick present window. Controller updates on every actual MoE
# tick; decoder sees the original complete native event frames once/token.
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE as MoE
orig_moe=MoE.step
arm_kind="baseline";arm_cost=0.;active=False;physical=[]
def choose_scale(kind,ca,atp,last_fraction):
    if kind=="fixed2":return 2.
    if kind=="baseline":return 1.
    if kind=="adapt_prop":
        if atp<.70 or last_fraction>.30:return 1.
        return 1.+7.*max(0.,min(1.,(ca-5.5)/2.0))
    raise ValueError(kind)
def moe_step(self,*args,**kwargs):
    global capture_pv
    if not active:return orig_moe(self,*args,**kwargs)
    ctx=kwargs["organism_context"];assert ctx is not None
    assert float(ctx.get("scco_ca_scale",1.))==1.
    ca_before=max(float(self.columns[j].pyr.ca.mean()) for j in (0,1))
    atp_before=min(float(c.chemistry.zone_atp[j]) for j in (0,1))
    prev=sum(int(torch.count_nonzero(self.columns[j]._last_s)) for j in (0,1))/(2*w)
    scale=choose_scale(arm_kind,ca_before,atp_before,prev) if c.chemistry.phase=="awake" else 1.
    cost=arm_cost if scale>1 else 0.
    kwargs["organism_context"]={**ctx,"scco_ca_scale":float(scale),"scco_ca_cost":float(cost)}
    pv_diag.clear();capture_pv=True
    out=orig_moe(self,*args,**kwargs)
    capture_pv=False
    for j in (0,1):
        col=self.columns[j];assert float(col._mod_ctx["scco_ca_scale"])==scale and float(col._mod_ctx["scco_ca_cost"])==cost
    removed=[float(self.columns[j].pyr.last_scco_ca_removed) for j in (0,1)]
    ca=[float(self.columns[j].pyr.ca.mean()) for j in (0,1)]
    peak_ca=[float(self.columns[j].pyr.ca.max()) for j in (0,1)]
    zonal=sum(int(torch.count_nonzero(self.columns[j]._last_s)) for j in (0,1))
    physical.append({"tick":int(self.global_clock_tick),"scale":scale,"cost":cost,"pump_load":cost*sum(removed),"removed":removed,
                     "ca_before":ca_before,"post_ca":ca,"peak_ca":peak_ca,"atp":atp_before,"firing_fraction":zonal/(2*w),
                     "previous_firing_fraction":prev,"phase":c.chemistry.phase,"pv":pv_diag.copy()})
    return out
MoE.step=moe_step
def arm(name,kind,cost,rg,norm):
    global arm_kind,arm_cost,active,residual_gain,normalize_trace
    arm_kind=kind;arm_cost=cost;residual_gain=rg;normalize_trace=norm
    rows=[];phys=[];quiet=0;worst=0
    for ep_i,seq in enumerate(heldout):
        assert data_sha256(c.export_runtime_state())==anchor_sha
        quiet=0
        for i,(x,y,onset) in enumerate(seq):
            physical.clear();active=True
            f,s,e=step(x,onset,"cpu");active=False
            assert len(physical)==4
            quiet=0 if e else quiet+1;worst=max(worst,quiet)
            rows.append({"episode":ep_i,"position":i,"target":y,"pred":int(s.argmax()) if e else None,"event":e,
                         "zonal_window":int(loop.last_zonal_spike_count),"mesh_winners_window":int(loop.last_mesh_winner_count),
                         "ticks":[v["tick"] for v in physical]})
            phys.extend(physical)
        restore(anchor,anchor_sha)
    print(json.dumps({"run":{"name":name,"attempted":len(rows),"physical_ticks":len(phys),
       "fit_available":fit_available,"eventful":sum(x["event"] for x in rows),"correct":sum(x["pred"]==x["target"] for x in rows) if fit_available else None,
       "max_quiet_tokens":worst,"peak_firing":max(x["firing_fraction"] for x in phys),
       "burst_gt_half":sum(x["firing_fraction"]>.5 for x in phys),"mean_firing":sum(x["firing_fraction"] for x in phys)/len(phys),
       "pump_load":sum(x["pump_load"] for x in phys),"min_atp":min(x["atp"] for x in phys),"peak_ca":max(max(x["peak_ca"]) for x in phys),
       "boost_ticks":sum(x["scale"]>1 for x in phys),"mean_scale":sum(x["scale"] for x in phys)/len(phys),"rows":rows,"physical":phys}}),flush=True)
try:
    mode="legacy"
    print(json.dumps({"window_protocol":{"native_ticks_per_token":4,"holdout_rng_offset":70000,"fixed_route":[0,1],
       "control_per_physical_tick":True,"fit_on_native_baseline_per_regime":True,"genuine_native_window_event":True}}),flush=True)
    for name,k,cost,rg,norm in (
        ("baseline","baseline",0.,0.,False),("trace01","baseline",0.,.01,False),("trace_norm","baseline",0.,0.,True),
        ("fixed2","fixed2",.25,0.,False),("fixed2_norm","fixed2",.25,0.,True),
        ("prop","adapt_prop",.25,0.,False),("prop_trace","adapt_prop",.25,.01,False)):
        arm(name,k,cost,rg,norm)
    print(json.dumps({"status":"complete","exact_restores":restore_count}),flush=True)
finally:MoE.step=orig_moe;cm.CorticalColumn.step=original
