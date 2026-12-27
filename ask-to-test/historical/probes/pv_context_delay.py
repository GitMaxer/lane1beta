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
DELAYS=(0,1,2,4,8,16)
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
def restore():
    c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
    assert data_sha256(c.export_runtime_state())==base_sha

def distractor(s):
    k=(s["label"]+(1,3,5)[s["block"]%3])%8
    x=torch.full((64,),.25);x[k*8:(k+1)*8]=3.
    # Same amplitude as original class cue; no target label fed to decoder.
    return x,k
def trial(s,policy,gap,interfere=False):
    global mode
    mode=policy
    _,_,cue_event=step(s["cue"],True)
    dis_id=None
    for i in range(gap):
        if interfere and i==gap-1:
            dx,dis_id=distractor(s);step(dx,False)
        else:step(torch.zeros_like(s["query"]),False)
    f,score,event=step(s["query"],False)
    return {"label":s["label"],"block":s["block"],"event":event,"cue_event":cue_event,
            "distractor":dis_id,"feature":loop.last_features.detach().clone(),
            "raster":f.spikes_by_zone.detach().cpu().clone()!=0,"logits":score.detach().clone()}
def capture(samples,policy,gap,interfere=False):
    obs=[]
    for s in samples:
        obs.append(trial(s,policy,gap,interfere))
        restore()
    return obs
def fit_at_delay(gap):
    aa=capture(train,"legacy",gap);bb=capture(train,"stable",gap)
    matched=[i for i,(a,b) in enumerate(zip(aa,bb)) if a["event"] and b["event"]]
    y=torch.tensor([aa[i]["label"] for i in matched],dtype=torch.long)
    counts=torch.bincount(y,minlength=8)
    print(json.dumps({"train_delay":gap,"train_attempted":len(train),"joint_eventful":len(matched),"class_support":counts.tolist()}),flush=True)
    if bool((counts==0).any()):return None
    A=torch.stack([aa[i]["feature"] for i in matched]);B=torch.stack([bb[i]["feature"] for i in matched])
    X=torch.cat((A,B));Y=torch.cat((y,y))
    acc=LocalProjector(loop.d_features,ids,ridge=.1)
    acc.observe_batch(X,Y,torch.ones(len(Y),dtype=torch.bool));acc.commit(loop)
    W=loop.w_projector.detach().clone()
    ss=loop.decoder_input(X)@W
    print(json.dumps({"fit_at":gap,"correct":int((ss.argmax(1)==Y).sum()),"observations":len(Y),"digest":data_sha256(W)}),flush=True)
    restore()
    return W
def evaluate_records(rows,W):
    X=torch.stack([r["feature"] for r in rows]);S=loop.decoder_input(X)@W;y=torch.tensor([r["label"] for r in rows])
    ev=torch.tensor([r["event"] for r in rows],dtype=torch.bool);pred=S.argmax(1)
    valid_dis=torch.tensor([r["distractor"] if r["distractor"] is not None else -1 for r in rows])
    return {"correct":int(((pred==y)&ev).sum()),"eventful":int(ev.sum()),"attempted":len(rows),
            "distractor_selected":int(((pred==valid_dis)&ev).sum()),
            "predictions":[int(v) if bool(e) else None for v,e in zip(pred,ev)]}
print(json.dumps({"protocol":{"zones":z,"width":w,"seed":seed,"warm_ticks":warm_ticks,"classes":8,
      "delays":DELAYS,"train_attempts_per_delay":len(train),"heldout_attempts_per_policy":len(heldout),
      "blank_delay_input":"zero external current; actual native tick", "distractor":"different class, same strength, immediately before identical query","short_fit_delay":1}}),flush=True)
try:
    frozen=fit_at_delay(1)
    if frozen is None:print(json.dumps({"status":"short fit missing support"}),flush=True);sys.exit(0)
    # Freeze the short-fit W first, before any longer-delay training outcome.
    for gap in DELAYS:
        matched=frozen if gap==1 else fit_at_delay(gap)
        for policy in ("legacy","stable","rotate"):
            for interfere in (False,True) if gap>0 else (False,):
                rows=capture(heldout,policy,gap,interfere)
                for name,W in (("frozen_short",frozen),("matched_delay",matched)):
                    if W is None:continue
                    result=evaluate_records(rows,W)
                    print(json.dumps({"result":{"policy":policy,"delay":gap,"distractor":interfere,"fit":name,**result}}),flush=True)
finally:cm.CorticalColumn.step=original
