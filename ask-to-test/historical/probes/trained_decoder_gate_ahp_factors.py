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
    rng=torch.Generator().manual_seed(seed+ (10000 if split=="train" else 30000))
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

import ziwago.core.neuron as nm
orig_neuron=nm.USNeuronPool.step
diagnostic_mode="control"
capture=False
current_label=None
current_anchor=None
factors={};fact_diag={};comparator_diag={}
def desc(t):
    x=t.detach().float().cpu().flatten()
    return {"mean":float(x.mean()),"max":float(x.max()),"min":float(x.min()),"q95":float(torch.quantile(x,.95))}
def g_ahp_calc(q,ca,h1,bk,scale):
    if not capture:return .08*ca*(1.0-h1)*bk
    key=(current_anchor,current_label,q.name)
    if diagnostic_mode=="control" and current_anchor in (24,25):
        factors[key]=(ca.detach().clone(),float(h1),float(bk))
    original=(ca,float(h1),float(bk))
    if diagnostic_mode in ("ca","h1","bk","all"):
        other=factors[(49-current_anchor,current_label,q.name)]
        ca,h1,bk=(other[0],h1,bk) if diagnostic_mode=="ca" else (ca,other[1],bk) if diagnostic_mode=="h1" else (ca,h1,other[2]) if diagnostic_mode=="bk" else other
    g=.08*ca*(1.0-h1)*bk
    fact_diag[q.name]={"native_ca":desc(original[0]),"used_ca":desc(ca),"native_h1":original[1],"native_bk":original[2],
        "used_h1":float(h1),"used_bk":float(bk),"clearance_scale":float(scale),"tau_ca":float(q.cfg.tau_ca),"g_ahp":desc(g)}
    return g
def comparator(q,v,th,refr):
    if not capture:return
    comparator_diag[q.name]={"max_gap":float((v-th).max()),"supra":int((v>th).sum()),"eligible":int(((v>th)&(refr<=0)).sum())}
ns=textwrap.dedent(inspect.getsource(orig_neuron));needle="g_ahp = 0.08 * self.ca * (1.0 - h1_blk) * bk_gain"
assert ns.count(needle)==1
ns=ns.replace(needle,"g_ahp = _factor(self,self.ca,h1_blk,bk_gain,calcium_clearance_scale)")
needle2="s = (self.v_s > theta_eff).float() * (self.refr <= 0).float()"
assert ns.count(needle2)==1
ns=ns.replace(needle2,"_cmp(self,self.v_s,theta_eff,self.refr)\n    "+needle2)
ng=dict(vars(nm));ng["_factor"]=g_ahp_calc;ng["_cmp"]=comparator
exec(compile(ns,"<native-ahp-factors>","exec"),ng);nm.USNeuronPool.step=ng["step"]
def get_target_names():return [c.moe_cortex.columns[i].pyr.name for i in (0,1)]
def record_tick(x,y,onset):
    global capture
    fact_diag.clear();comparator_diag.clear();capture=True
    r=event_tick(x,onset);capture=False
    names=get_target_names()
    return {"target":y,**r,"factors":{k:fact_diag[k] for k in names if k in fact_diag},
    "comparator":{k:comparator_diag[k] for k in names if k in comparator_diag},
    "after_ca":{k:desc(c.moe_cortex.columns[i].pyr.ca) for i,k in enumerate(names)},
    "post_clearance":{k:float(c.moe_cortex.columns[i].pyr.last_scco_ca_removed) for i,k in enumerate(names)},
    "phase":c.chemistry.phase,"zone_atp":[float(x) for x in c.chemistry.zone_atp]}
try:
    mode="legacy"
    anchors={};current_anchor=None
    traces=[]
    for i,(x,y,onset) in enumerate(heldout[0]+heldout[1]):
        if i in (24,25):anchors[i]=(c.export_runtime_state(),data_sha256(c.export_runtime_state()))
        r=record_tick(x,y,onset);traces.append({"position":i,**r})
    print(json.dumps({"baseline":traces}),flush=True)
    restore(anchor,anchor_sha)
    if z==8 and w==512:
        stim={}
        for x,y,onset in heldout[0]:stim.setdefault(y,x)
        assert len(stim)==16
        for arm in ("control","ca","h1","bk","all"):
            diagnostic_mode=arm
            for i,(st,sha) in anchors.items():
                current_anchor=i
                for label,x in sorted(stim.items()):
                    current_label=label;restore(st,sha)
                    rr=record_tick(x,label,False)
                    print(json.dumps({"probe":{"anchor_position":i,"anchor_sha":sha,"intervention":arm,**rr}}),flush=True)
    restore(anchor,anchor_sha)
    print(json.dumps({"status":"complete","exact_restores":restore_count}),flush=True)
finally:
    nm.USNeuronPool.step=orig_neuron;cm.CorticalColumn.step=original
