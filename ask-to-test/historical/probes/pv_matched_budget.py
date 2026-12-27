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
cpu_only=True
distinct=float(sys.argv[4])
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
    start=32+label*2;x[start:start+2]=distinct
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

# Predeclare policies and split before looking at any heldout feature.
original=cm.CorticalColumn.step
src=textwrap.dedent(inspect.getsource(original));needle="topk_indices = pyr_s.topk(k, dim=1).indices"
assert src.count(needle)==1
src=src.replace(needle,"topk_indices = _select_pv(self,pyr_s,k)")
mode="legacy"
# Unseen deterministic rotation over a precommitted cell ordering, no
# data/label influence and no hardware-specific branches.
perms={id(col):torch.randperm(w,generator=torch.Generator().manual_seed(seed+50000+i))
       for i,col in enumerate(c.moe_cortex.columns)}
# Object identities may be refreshed by restore; semantic column names stable.
perm_names={col.pyr.name:perms[id(col)] for col in c.moe_cortex.columns}
assert len(perm_names)==z
def select(col,spikes,k):
    if mode=="legacy":return spikes.topk(k,dim=1).indices
    if mode=="stable":return torch.argsort(spikes,dim=1,descending=True,stable=True)[:,:k]
    if mode=="rotate":
        order=torch.roll(perm_names[col.pyr.name].to(spikes.device),int(c.moe_cortex.global_clock_tick)%w)
        chosen=torch.argsort(spikes.index_select(1,order),dim=1,descending=True,stable=True)[:,:k]
        return order[chosen]
    raise ValueError(mode)
globs=dict(vars(cm));globs["_select_pv"]=select
exec(compile(src,"<disposable-pv-domain-training>","exec"),globs)
cm.CorticalColumn.step=globs["step"]
def capture(split,policy):
    global mode
    mode=policy
    records=[]
    for ep_i,ep in enumerate(split):
        for i,(x,target,onset) in enumerate(ep):
            f,scores,event=step(x,onset,"cpu")
            records.append({"episode":ep_i,"position":i,"label":target,"event":event,
                "feature":loop.last_features.detach().clone(),"raster":f.spikes_by_zone.detach().cpu().clone()!=0})
        c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        assert data_sha256(c.export_runtime_state())==base_sha
    return records
try:
    train_a=capture(train,"legacy");train_b=capture(train,"stable")
    assert len(train_a)==len(train_b)==128
    # Additional independent stimulus variants with the same class and
    # position schedule, captured once through the original physiology.
    rng=torch.Generator().manual_seed(seed+30000)
    extra=[]
    for ep in train:
        seq=[]
        for _,k,onset in ep:
            scale=float(.80+.4*torch.rand((),generator=rng))
            noise=torch.rand(64,generator=rng)*.20
            seq.append(((prototypes[k]*scale+noise).contiguous(),k,onset))
        extra.append(seq)
    extra_sha={data_sha256(a) for ep in extra for a,_,_ in ep}
    assert len(extra_sha)==128 and not(extra_sha&train_sha) and not(extra_sha&heldout_sha)
    train_c=capture(extra,"legacy")
    # Match exact valid input positions and class counts across ALL fits.
    matched=[i for i,(a,b,c0) in enumerate(zip(train_a,train_b,train_c)) if a["event"] and b["event"] and c0["event"]]
    ys=torch.tensor([train_a[i]["label"] for i in matched])
    assert all(train_a[i]["label"]==train_b[i]["label"]==train_c[i]["label"] for i in matched)
    counts=torch.bincount(ys,minlength=16)
    A=torch.stack([train_a[i]["feature"] for i in matched])
    B=torch.stack([train_b[i]["feature"] for i in matched])
    C=torch.stack([train_c[i]["feature"] for i in matched])
    Y=torch.cat((ys,ys))
    print(json.dumps({"protocol":{"zones":z,"width":w,"neurons":z*w,"seed":seed,"difficulty":distinct,
      "train_attempts":128,"train_matched_events":len(matched),"train_label_support":counts.tolist(),
      "heldout_attempts_per_policy":64,"candidate_count":16,"no_train_extra_holdout_overlap":True,
      "fit_protocols":"single legacy; duplicate legacy; duplicate stable; paired physical views; paired same-physiology independent stimulus; paired physical views ridge=.2 to equalize effective penalty"}}),flush=True)
    candidates={}
    for fitname,X,y,lam in (
        ("single_legacy",A,ys,.1),
        ("duplicate_legacy",torch.cat((A,A)),Y,.1),
        ("duplicate_stable",torch.cat((B,B)),Y,.1),
        ("paired_views",torch.cat((A,B)),Y,.1),
        ("independent_stimuli",torch.cat((A,C)),Y,.1),
        ("paired_views_equal_effective_ridge",torch.cat((A,B)),Y,.2)):
        acc=LocalProjector(loop.d_features,ids,ridge=lam,device="cpu")
        acc.observe_batch(X,y,torch.ones(len(y),dtype=torch.bool))
        expected=counts if len(y)==len(ys) else 2*counts
        assert torch.equal(acc.counts,expected)
        acc.commit(loop)
        W=loop.w_projector.detach().clone()
        scores=loop.decoder_input(X)@W
        candidates[fitname]=W
        print(json.dumps({"fit":{"name":fitname,"observations":len(y),"ridge":lam,
              "correct":int((scores.argmax(1)==y).sum()),"n":len(y),"weight_sha":data_sha256(W)}}),flush=True)
        c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        assert data_sha256(c.export_runtime_state())==base_sha
    # Algebraic control: duplicating exactly the same row changes only the
    # effective regularization, so W should equal the single-view lambda/2 fit.
    half=LocalProjector(loop.d_features,ids,ridge=.05,device="cpu")
    half.observe_batch(A,ys,torch.ones(len(ys),dtype=torch.bool));half.commit(loop)
    dmax=float((loop.w_projector-candidates["duplicate_legacy"]).abs().max())
    torch.testing.assert_close(loop.w_projector,candidates["duplicate_legacy"],rtol=1e-5,atol=2e-6)
    print(json.dumps({"duplicate_equivalence":{"duplicate_lambda":.1,"single_lambda":.05,"max_abs_weight_difference":dmax}}),flush=True)
    c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
    assert data_sha256(c.export_runtime_state())==base_sha
    # All holdout features captured once per policy, no training or selection.
    evals={policy:capture(heldout,policy) for policy in ("legacy","stable","rotate")}
    joint=[i for i in range(64) if all(rows[i]["event"] for rows in evals.values())]
    print(json.dumps({"heldout_joint_eventful":len(joint),"per_policy_coverage":{k:sum(r["event"] for r in v) for k,v in evals.items()},"attempted":64}),flush=True)
    for fitname,W in candidates.items():
        scores={};metrics={}
        for policy,rows in evals.items():
            features=torch.stack([r["feature"] for r in rows])
            S=loop.decoder_input(features)@W
            y=torch.tensor([r["label"] for r in rows])
            events=torch.tensor([r["event"] for r in rows],dtype=torch.bool)
            pred=S.argmax(1);actual=pred==y
            scores[policy]=S
            metrics[policy]={"correct_eventful":int((actual&events).sum()),"eventful":int(events.sum()),"attempted":len(rows),
                             "correct_joint":int(actual[joint].sum()),"joint":len(joint)}
        pairs=[]
        for a,b in (("legacy","stable"),("legacy","rotate"),("stable","rotate")):
            xa,xb=scores[a],scores[b]
            shared=[i for i in range(64) if evals[a][i]["event"] and evals[b][i]["event"]]
            flips=int((xa.argmax(1)[shared]!=xb.argmax(1)[shared]).sum())
            both_correct=int(sum(int(xa[i].argmax())==evals[a][i]["label"] and int(xb[i].argmax())==evals[b][i]["label"] for i in shared))
            pairs.append({"pair":[a,b],"joint_eventful":len(shared),"winner_flips":flips,
                          "event_gate_flips":sum(evals[a][i]["event"]!=evals[b][i]["event"] for i in range(64)),
                          "spike_differences":int(sum((evals[a][i]["raster"]!=evals[b][i]["raster"]).sum() for i in range(64))),
                          "both_correct":both_correct})
        worst_joint=min(m["correct_joint"] for m in metrics.values())
        all_same=int(sum(len({int(scores[k][i].argmax()) for k in scores})==1 for i in joint))
        all_correct=int(sum(all(int(scores[k][i].argmax())==evals[k][i]["label"] for k in scores) for i in joint))
        print(json.dumps({"result":{"fit":fitname,"metrics":metrics,"pairwise":pairs,"worst_policy_correct_joint":worst_joint,
                         "joint":len(joint),"all_three_winner_equal":all_same,"all_three_correct":all_correct}}),flush=True)
        # Native recipient check, actual W installed, heldout replay of first
        # episode on unseen policy. Compare actual predict with saved features.
        loop.w_projector.copy_(W)
        mode="rotate"
        for i,(x,target,onset) in enumerate(heldout[0]):
            f,logits,event=step(x,onset,"cpu")
            torch.testing.assert_close(logits,scores["rotate"][i],rtol=1e-5,atol=2e-6)
            assert event==evals["rotate"][i]["event"]
        c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        assert data_sha256(c.export_runtime_state())==base_sha
        print(json.dumps({"native_recipient_verified":fitname,"replayed_positions":32,"exact_restore":True}),flush=True)
finally:cm.CorticalColumn.step=original
