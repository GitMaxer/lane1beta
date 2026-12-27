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
z,w,seed,gap=map(int,sys.argv[1:5])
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
def trial(s,policy,ablation=None):
    global mode
    mode=policy
    fc,_,cue_event=step(s["neutral"] if ablation=="neutral" else s["cue"],True)
    raster_history=[fc.spikes_by_zone.detach().cpu().clone()!=0]
    if gap:
        for i in range(gap):
            fg,_,_=step(s["spacer"],False)
            raster_history.append(fg.spikes_by_zone.detach().cpu().clone()!=0)
    if ablation=="no_history":loop.trace_control="no-history"
    f,score,event=step(s["query"],False)
    row={"label":s["label"],"block":s["block"],"event":event,"cue_event":cue_event,"feature":loop.last_features.detach().clone(),
         "raster":f.spikes_by_zone.detach().cpu().clone()!=0,"raster_history":torch.stack(raster_history+[f.spikes_by_zone.detach().cpu().clone()!=0]),"logits":score.detach().clone()}
    return row
def capture(samples,policy,ablation=None):
    obs=[]
    for s in samples:
        obs.append(trial(s,policy,ablation))
        restore()
    return obs
try:
    aa=capture(train,"legacy");bb=capture(train,"stable")
    matched=[i for i,(a,b) in enumerate(zip(aa,bb)) if a["event"] and b["event"]]
    ys=torch.tensor([aa[i]["label"] for i in matched]);counts=torch.bincount(ys,minlength=8)
    print(json.dumps({"protocol":{"zones":z,"width":w,"neurons":z*w,"seed":seed,"gap":gap,"classes":8,"warm_ticks":warm_ticks,
      "train_attempts":len(train),"train_joint_eventful":len(matched),"train_label_support":counts.tolist(),
      "heldout_attempts":len(heldout),"same_query_within_block":True,"fresh_anchor_per_trial":True,
      "chance":.125,"ridge":.1}}),flush=True)
    if bool((counts==0).any()):
        print(json.dumps({"result_status":"insufficient_native_support"}),flush=True);sys.exit(0)
    A=torch.stack([aa[i]["feature"] for i in matched]);B=torch.stack([bb[i]["feature"] for i in matched])
    weights={}
    for name,X in (("duplicate_legacy",torch.cat((A,A))),("paired_views",torch.cat((A,B)))):
        y=torch.cat((ys,ys));acc=LocalProjector(loop.d_features,ids,ridge=.1)
        acc.observe_batch(X,y,torch.ones(len(y),dtype=torch.bool));acc.commit(loop)
        W=loop.w_projector.detach().clone();weights[name]=W
        train_score=loop.decoder_input(X)@W
        print(json.dumps({"fit":{"name":name,"correct":int((train_score.argmax(1)==y).sum()),"n":len(y),"digest":data_sha256(W)}}),flush=True)
        restore()
    evals={policy:capture(heldout,policy) for policy in ("legacy","stable","rotate")}
    evals["no_history"]=capture(heldout,"legacy","no_history")
    # Same neutral cue and starting state for all labels: one real trial per
    # block is repeated in evaluation for all 8 labels, an exact no-cue control.
    neutral={}
    for policy in ("legacy","stable","rotate"):
        byblock={b:heldout[next(i for i,s in enumerate(heldout) if s["block"]==b)] for b in range(3)}
        control={}
        for b,s in byblock.items():
            control[b]=trial(s,policy,"neutral");restore()
        neutral[policy]=[{**control[s["block"]],"label":s["label"]} for s in heldout]
    joint=[i for i in range(len(heldout)) if all(evals[k][i]["event"] for k in ("legacy","stable","rotate"))]
    for name,W in weights.items():
        scores={};metrics={}
        for policy,rows in {**evals,**{"neutral_"+k:v for k,v in neutral.items()}}.items():
            X=torch.stack([r["feature"] for r in rows]);y=torch.tensor([r["label"] for r in rows])
            S=loop.decoder_input(X)@W;pred=S.argmax(1);ev=torch.tensor([r["event"] for r in rows])
            scores[policy]=S
            metrics[policy]={"correct":int(((pred==y)&ev).sum()),"eventful":int(ev.sum()),"attempted":len(rows),
                        "correct_joint":int(((pred==y)&ev)[joint].sum()),"joint":len(joint)}
        pairs=[]
        for a,b in (("legacy","stable"),("legacy","rotate"),("stable","rotate")):
            pa,pb=scores[a].argmax(1),scores[b].argmax(1)
            both=[i for i in range(len(heldout)) if evals[a][i]["event"] and evals[b][i]["event"]]
            pairs.append({"pair":[a,b],"joint":len(both),"winner_flips":int((pa[both]!=pb[both]).sum()),
              "event_gate_flips":sum(evals[a][i]["event"]!=evals[b][i]["event"] for i in range(len(heldout))),
              "all_trial_spike_differences":int(sum((evals[a][i]["raster_history"]!=evals[b][i]["raster_history"]).sum() for i in range(len(heldout)))),
              "query_spike_differences":int(sum((evals[a][i]["raster"]!=evals[b][i]["raster"]).sum() for i in range(len(heldout))))})
        all_correct=int(sum(all(int(scores[k][i].argmax())==heldout[i]["label"] for k in ("legacy","stable","rotate")) for i in joint))
        print(json.dumps({"result":{"fit":name,"metrics":metrics,"pairs":pairs,"joint":len(joint),
           "all_three_correct":all_correct,"all_three_equal":int(sum(len({int(scores[k][i].argmax()) for k in ("legacy","stable","rotate")})==1 for i in joint))}}),flush=True)
        # Native recipient verification from exact common base with installed W.
        # The weight influences prediction but never enters fixed input stimulus.
        loop.w_projector.copy_(W)
        shadow=c.export_runtime_state();shadow_sha=data_sha256(shadow)
        ncheck=0
        for i in range(min(8,len(heldout))):
            row=trial(heldout[i],"rotate")
            torch.testing.assert_close(row["logits"],scores["rotate"][i],rtol=1e-5,atol=2e-6)
            assert row["event"]==evals["rotate"][i]["event"]
            c.load_runtime_state(shadow,remove_missing_attributes=True,_transactional=False)
            assert data_sha256(c.export_runtime_state())==shadow_sha
            ncheck+=1
        restore()
        print(json.dumps({"native_recipient_verified":name,"positions":ncheck,"exact_restore":True}),flush=True)
finally:cm.CorticalColumn.step=original
