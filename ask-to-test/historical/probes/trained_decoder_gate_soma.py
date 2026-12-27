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

# Out-of-state observation of exact comparator before refractory/down logic.
import ziwago.core.neuron as nm
orig_neuron=nm.USNeuronPool.step
old_col=cm.CorticalColumn.step
obs_enabled=False
diag_neurons={};diag_cols={}
intervention="control"
reference={}
ref_theta={}
ref_soma={}
soma_diag={}
current_label=None
current_anchor=None
def describe(t):
    z=t.detach().float().cpu().flatten()
    return {"mean":float(z.mean()),"min":float(z.min()),"max":float(z.max()),"nonzero":int(torch.count_nonzero(z))}
def comparator(q,v,th,refr):
    if not obs_enabled:return
    ids={col.pyr.name:j for j,col in enumerate(c.moe_cortex.columns)}
    if q.name not in ids:return
    if current_anchor==24 and intervention=="control":ref_theta[(current_label,q.name)]=th.detach().clone()
    gap=(v-th).detach().cpu().flatten()
    diag_neurons[str(ids[q.name])]={"gap":gap.tolist(),"voltage":v.detach().cpu().flatten().tolist(),"threshold":th.detach().cpu().flatten().tolist(),
         "refractory":refr.detach().cpu().flatten().tolist(),"supra":int((gap>0).sum()),"raw_eligible":int(((v>th)&(refr<=0)).sum()),
         "down_before":int(q.down_phase_mask.sum()),"energy":describe(q.energy)}
def column_observer(col,basal,ff,rec,nmda,pv,sst):
    if not obs_enabled:return basal,nmda,pv,sst
    ids={q.pyr.name:j for j,q in enumerate(c.moe_cortex.columns)}
    diag_cols[str(ids[col.pyr.name])]={"ff":describe(ff),"rec":describe(rec),"nmda":describe(nmda),"pv":describe(pv),"sst":describe(sst)}
    key=(current_label,col.pyr.name)
    if current_anchor==24 and intervention=="control":
        reference[key]=[x.detach().clone() for x in (basal,ff,rec,nmda,pv,sst)]
    if intervention in ("control","met","ahp","m_current","effective_gaba","vd","va","all_soma_terms"):return basal,nmda,pv,sst
    B,F,R,N,P,S=reference[key]
    if intervention=="rec":return (basal+.5*(R-rec)).clamp_min(0),nmda,pv,sst
    if intervention=="ff":return (basal+F-ff).clamp_min(0),nmda,pv,sst
    if intervention=="basal":return B,nmda,pv,sst
    if intervention=="nmda":return basal,N,pv,sst
    if intervention=="pv":return basal,nmda,P,sst
    if intervention=="sst":return basal,nmda,pv,S
    if intervention=="threshold_shift":return basal,nmda,pv,sst
    raise ValueError(intervention)
def soma_terms(q,g_inh,g_met,g_m,g_ahp,vd,va):
    if not obs_enabled:return g_inh,g_met,g_m,g_ahp,vd,va
    key=(current_label,q.name)
    terms=(g_inh,g_met,g_m,g_ahp,vd,va)
    if current_anchor==24 and intervention=="control":ref_soma[key]=[t.detach().clone() for t in terms]
    if key not in ref_soma:return terms
    ref=ref_soma[key]
    names=("effective_gaba","met","m_current","ahp","vd","va")
    soma_diag[q.name]={k:describe(v) for k,v in zip(names,terms)}
    if intervention=="all_soma_terms":return tuple(ref)
    if intervention in names:
        i=names.index(intervention)
        result=list(terms);result[i]=ref[i]
        return tuple(result)
    return terms
def theta_apply(q,th):
    if not obs_enabled:return th
    if intervention=="theta":return ref_theta.get((current_label,q.name),th)
    if intervention=="threshold_shift" and (current_label,q.name) in ref_theta:return th-1.5
    return th
ns=textwrap.dedent(inspect.getsource(orig_neuron));needle="s = (self.v_s > theta_eff).float() * (self.refr <= 0).float()"
assert ns.count(needle)==1
ns=ns.replace(needle,"theta_eff = _native_theta(self,theta_eff)\n    _native_observe(self,self.v_s,theta_eff,self.refr)\n    "+needle)
needle_s="g_gpcr = g_m + g_ahp"
assert ns.count(needle_s)==1
ns=ns.replace(needle_s,"g_inh,g_met,g_m,g_ahp,_diag_vd,_diag_va = _soma_terms(self,g_inh,g_met,g_m,g_ahp,self.v_d,self.v_a)\n    "+needle_s)
needle_v="c.g_d * self.v_d + c.g_a * self.v_a"
assert ns.count(needle_v)==1
ns=ns.replace(needle_v,"c.g_d * _diag_vd + c.g_a * _diag_va")
ng=dict(vars(nm));ng["_soma_terms"]=soma_terms;ng["_native_observe"]=comparator;ng["_native_theta"]=theta_apply
exec(compile(ns,"<native-comparator-observe>","exec"),ng);nm.USNeuronPool.step=ng["step"]
cs=src.replace("out = self.pyr.step(basal, g_nmda, g_gaba_pv, i_ext,","basal,g_nmda,g_gaba_pv,g_sst_apical = _native_col(self,basal,g_ampa,g_rec,g_nmda,g_gaba_pv,g_sst_apical)\n    out = self.pyr.step(basal, g_nmda, g_gaba_pv, i_ext,")
assert cs!=src
cg=dict(globs);cg["_native_col"]=column_observer
exec(compile(cs,"<native-column-observe>","exec"),cg);cm.CorticalColumn.step=cg["step"]
try:
    # Preserve identical baseline prefix and save two adjacent physical anchors.
    mode="legacy"
    base_trace=[];anchors={}
    for i,(x,y,onset) in enumerate(heldout[0]):
        if i in (24,25):anchors[i]=(c.export_runtime_state(),data_sha256(c.export_runtime_state()))
        r=event_tick(x,onset);base_trace.append({"position":i,"target":y,**r})
    print(json.dumps({"baseline":base_trace}),flush=True)
    restore(anchor,anchor_sha)
    stim={}
    for x,y,onset in heldout[0]:stim.setdefault(y,x)
    assert len(stim)==16
    for i,(st,sha) in anchors.items():
        current_anchor=i
        for label,x in sorted(stim.items()):
            current_label=label
            for arm in ("control",) if i==24 else ("control","effective_gaba","met","m_current","ahp","vd","va","all_soma_terms"):
                intervention=arm
                restore(st,sha)
                diag_neurons.clear();diag_cols.clear();soma_diag.clear();obs_enabled=True
                r=event_tick(x,False);obs_enabled=False
                # Per-cell comparator arrays saved in preceding observation experiment;
                # here retain compact signed margins and eligibility; no fake gate.
                compact={k:{"max_gap":max(n["gap"]),"mean_gap":sum(n["gap"])/len(n["gap"]),"supra":n["supra"],"raw_eligible":n["raw_eligible"],"down_before":n["down_before"]} for k,n in diag_neurons.items()}
                print(json.dumps({"probe":{"anchor_position":i,"anchor_sha":sha,"target":label,"intervention":arm,**r,"columns":diag_cols,"soma":soma_diag,"neurons":compact}}),flush=True)
    restore(anchor,anchor_sha)
    print(json.dumps({"status":"complete","exact_restores":restore_count}),flush=True)
finally:
    nm.USNeuronPool.step=orig_neuron;cm.CorticalColumn.step=original
