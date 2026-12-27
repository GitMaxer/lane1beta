"""CPU native contextual delayed-token diagnostic, no production data."""
import copy,inspect,json,os,random,sys,textwrap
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
z,w,seed=map(int,sys.argv[1:4])
DELAYS=tuple(map(int,sys.argv[4:])) or (0,1,2,4,8,16)
torch.set_num_threads(min(2,len(os.sched_getaffinity(0))))
random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
c=tiny_core();cfg=copy.deepcopy(c.life.cfg);cfg.ticks_per_token=1
del c.life
c.seed=seed;c.collect_telemetry=False
c.moe_cortex=SparselyGatedCorticalMoE(z,w,64,seed=seed,collect_telemetry=False)
c.son_column=SONReflectiveColumn(w,z,64,seed=seed)
c.chemistry=OrganismPhysiology(z)
c.spiking_language_loop=CoincidenceLanguageLoop(c.moe_cortex,seed=seed+1,collect_telemetry=False)
loop=c.spiking_language_loop;ids=list(range(8));loop.ensure_tokens(ids)
c.enable_integrated_organism(cfg)
for col in c.moe_cortex.columns:
    col.pyr.cfg.stochastic=False;col.pyr.cfg.c_m=.1;col.pyr.cfg.refractory=0
    col.w_ff.w_slow.fill_(2.);col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False
c.to("cpu")
def step(x,onset):
    out=c.life.present(c,x,plastic_override=False,hippocampal_learning_override=False,route_lock_ids=[0,1])
    out.language_onset=onset
    scores=loop.predict(out,loop.token_ids)
    assert len(out.zone_event_frames)==1 and torch.isfinite(scores).all()
    return out.zone_event_frames[0],scores,bool(loop.last_spike_nonzero)
warm_ticks=10 if w==128 else 9
for t in range(warm_ticks):step(torch.full((64,),3.),t%8==0)
base=c.export_runtime_state();base_sha=data_sha256(base);orig_w=loop.w_projector.detach().clone()
def blocks(split,n):
    rng=torch.Generator().manual_seed(seed+(10000 if split=="train" else 20000))
    result=[]
    for b in range(n):
        # Query, spacer, and neutral cue depend only on block, not target.
        query=torch.full((64,),2.5)+torch.rand(64,generator=rng)*.4
        spacer=torch.full((64,),1.5)+torch.rand(64,generator=rng)*.4
        neutral=torch.full((64,),1.0)+torch.rand(64,generator=rng)*.2
        order=torch.randperm(8,generator=rng).tolist()
        samples=[]
        for k in order:
            # Distinct earlier cue only. Exact same current query and
            # optional spacer for every class in the block.
            cue=torch.full((64,),.25)
            cue[k*8:(k+1)*8]=3.
            cue=cue*float(.85+.3*torch.rand((),generator=rng))+torch.rand(64,generator=rng)*.2
            samples.append({"label":k,"cue":cue,"query":query,"spacer":spacer,"neutral":neutral,"block":b})
        result.extend(samples)
    return result
train=blocks("train",4);heldout=blocks("heldout",3)
assert not ({data_sha256(s["query"]) for s in train}&{data_sha256(s["query"]) for s in heldout})
assert all(len({data_sha256(s["query"]) for s in train if s["block"]==b})==1 for b in range(4))
assert all(len({data_sha256(s["query"]) for s in heldout if s["block"]==b})==1 for b in range(3))
original=cm.CorticalColumn.step
src=textwrap.dedent(inspect.getsource(original));needle="topk_indices = pyr_s.topk(k, dim=1).indices"
assert src.count(needle)==1
src=src.replace(needle,"topk_indices = _select_pv(self,pyr_s,k)")
mode="legacy"
perm_names={col.pyr.name:torch.randperm(w,generator=torch.Generator().manual_seed(seed+50000+i))
            for i,col in enumerate(c.moe_cortex.columns)}
def select(col,spikes,k):
    if mode=="legacy":return spikes.topk(k,dim=1).indices
    if mode=="stable":return torch.argsort(spikes,dim=1,descending=True,stable=True)[:,:k]
    if mode=="rotate":
        order=torch.roll(perm_names[col.pyr.name],int(c.moe_cortex.global_clock_tick)%w)
        return order[torch.argsort(spikes.index_select(1,order),dim=1,descending=True,stable=True)[:,:k]]
    raise ValueError(mode)
globs=dict(vars(cm));globs["_select_pv"]=select
exec(compile(src,"<context-probe>","exec"),globs)
cm.CorticalColumn.step=globs["step"]
restore_count=0
def restore():
    global restore_count
    restore_count+=1
    c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
    assert data_sha256(c.export_runtime_state())==base_sha

def distractor(s):
    k=(s["label"]+(1,3,5)[s["block"]%3])%8
    x=torch.full((64,),.25);x[k*8:(k+1)*8]=3.
    # Same amplitude as original class cue; no target label fed to decoder.
    return x,k

# Predeclared exact matched stimulus pairs. Equal ticks, same cue/query.
def trial(s,policy,gap,kind):
    global mode
    mode=policy
    cue=s["neutral"] if kind.startswith("neutral_") else s["cue"]
    step(cue,True)
    events=[]
    for i in range(gap):
        x=s["spacer"] if kind.endswith("active") else torch.zeros_like(s["query"])
        _,_,e=step(x,False);events.append(e)
    f,score,event=step(s["query"],False)
    return {"label":s["label"],"block":s["block"],"event":event,"gap_events":events,
            "feature":loop.last_features.detach().clone(),"raster":f.spikes_by_zone.detach().cpu().clone()!=0}
def capture(samples,policy,gap,kind):
    obs=[]
    for s in samples:
        obs.append(trial(s,policy,gap,kind));restore()
    return obs
def fit(records,inds):
    y=torch.tensor([records[0][i]["label"] for i in inds],dtype=torch.long)
    support=torch.bincount(y,minlength=8)
    if bool((support==0).any()):return None,support.tolist()
    X=torch.cat([torch.stack([rows[i]["feature"] for i in inds]) for rows in records])
    Y=y.repeat(len(records))
    acc=LocalProjector(loop.d_features,ids,ridge=.1)
    acc.observe_batch(X,Y,torch.ones(len(Y),dtype=torch.bool));acc.commit(loop)
    W=loop.w_projector.detach().clone();restore()
    return W,support.tolist()
def evaluate(rows,W):
    X=torch.stack([r["feature"] for r in rows]);S=loop.decoder_input(X)@W
    y=torch.tensor([r["label"] for r in rows]);ev=torch.tensor([r["event"] for r in rows],dtype=torch.bool);pred=S.argmax(1)
    return {"correct":int(((pred==y)&ev).sum()),"eventful":int(ev.sum()),"attempted":len(rows),
         "gap_events":sum(sum(r["gap_events"]) for r in rows),
         "predictions":[int(v) if bool(e) else None for v,e in zip(pred,ev)]}
print(json.dumps({"protocol":{"zones":z,"width":w,"seed":seed,"delays":DELAYS,"warm_ticks":warm_ticks,"train":len(train),"heldout":len(heldout),"labels":[r["label"] for r in heldout],"anchor_sha":base_sha,
"spacer":"same block-specific strictly class-neutral input each tick; blank is zero external input",
"fit":"paired legacy+stable, identical jointly eventful training position support for blank and active; cross-fit and frozen zero-delay baseline","neutral_control":"one class-agnostic neutral cue per block, same query and spacer, evaluated against balanced classes"}}),flush=True)
policies=("legacy","stable","rotate")
try:
    frozen=None
    for gap in DELAYS:
        kinds=("blank",) if gap==0 else ("blank","active")
        tr={(kind,p):capture(train,p,gap,kind) for kind in kinds for p in policies[:2]}
        inds=[i for i in range(len(train)) if all(rows[i]["event"] for rows in tr.values())]
        fits={}
        for kind in kinds:
            W,support=fit([tr[kind,p] for p in policies[:2]],inds);fits[kind]=W
            print(json.dumps({"training":{"delay":gap,"kind":kind,"joint_support":support,"fit":W is not None}}),flush=True)
        if gap==0:frozen=fits["blank"]
        assert frozen is not None
        for p in policies:
            rows={kind:capture(heldout,p,gap,kind) for kind in kinds}
            if gap>0:
                a,b=rows["blank"],rows["active"]
                print(json.dumps({"paired":{"delay":gap,"policy":p,"joint_eventful":sum(x["event"] and y["event"] for x,y in zip(a,b)),
                   "raster_diff":sum(int((x["raster"]!=y["raster"]).sum()) for x,y in zip(a,b))}}),flush=True)
            for kind in kinds:
                for fit_name,W in [("frozen_zero",frozen)]+list(fits.items()):
                    if W is None:continue
                    print(json.dumps({"result":{"delay":gap,"input":kind,"fit":fit_name,"policy":p,**evaluate(rows[kind],W)}}),flush=True)
                # Same neutral cue/query per block, balanced null. Actual trial once per block.
                W=fits[kind]
                if W is not None:
                    null=capture([next(s for s in heldout if s["block"]==b) for b in range(3)],p,gap,"neutral_"+kind)
                    # each null trial repeated as rows/labels for balanced evaluation, not independent trials
                    expanded=[{**null[s["block"]],"label":s["label"]} for s in heldout]
                    print(json.dumps({"null":{"delay":gap,"input":kind,"policy":p,**evaluate(expanded,W)}}),flush=True)
    print(json.dumps({"status":"complete","exact_restores":restore_count}),flush=True)
finally:cm.CorticalColumn.step=original
