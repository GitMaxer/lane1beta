"""Actual native event trace capture and explicit readout-only historical replay.

No physical replay claim: native learn_batch without outs_window writes only
the projector. Historical representations can differ from current encoders.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math,random
import torch

_SCOPE=ContextVar("cam_event_replay_capture",default=None)
_FORMAT="cam.event-projector-replay.v1"
_MAX=128


@dataclass(frozen=True)
class ReplayPolicy:
    mode:str="uniform"
    budget:int=16
    gain:float=1.
    seed:int=17
    def __post_init__(self):
        if (self.mode not in ("uniform","error","balanced_error","recent")
            or type(self.budget) is not int or not 1<=self.budget<=64
            or type(self.gain) not in (int,float) or not math.isfinite(self.gain) or not 0<self.gain<=2.5
            or type(self.seed) is not int or not 0<=self.seed<=2**32-1):
            raise ValueError("Bounded local historical replay policy")


@dataclass(frozen=True)
class EventRetentionPolicy:
    mode:str="all"
    budget:int=128
    seed:int=17
    def __post_init__(self):
        if (self.mode not in ("all","delta","recent","uniform","online_gram","online_sketch") or type(self.budget) is not int
            or not 1<=self.budget<=_MAX or (self.mode=="all" and self.budget!=_MAX)
            or (self.mode in ("online_gram","online_sketch") and self.budget>64)
            or type(self.seed) is not int or not 0<=self.seed<=2**32-1):
            raise ValueError("Bounded native event retention policy")


@contextmanager
def event_replay_capture_trial(core,*,training_sha256,source_sha256,retention=EventRetentionPolicy(),disposable=False):
    from .cam_mistake_projector import _SCOPE as mistake
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    m=mistake.get();loop=core.spiking_language_loop
    if (type(retention) is not EventRetentionPolicy or disposable is not True or _SCOPE.get() is not None or m is None or m["core"] is not core
        or m["fork"]["manifest"]!=training_sha256 or m["policy"].mode!="observe"
        or runtime_source_sha256()!=source_sha256 or core._evaluation_depth or core.life.training_active
        or getattr(loop,"decoder_axis",None) is not None or getattr(loop,"cam_event_replay_bank",None) is not None
        or loop.w_projector.device.type!="cpu" or loop.w_projector.dtype!=torch.float32):
        raise ValueError("Exact disposable actual observed native training replay capture required")
    bank=[];loop.cam_event_replay_bank=bank
    s=dict(core=core,loop=loop,mistake=m,bank=bank,manifest=training_sha256,source=source_sha256,slots=set(),
           retention=retention,random=random.Random(retention.seed),pending=None,priorities={},observed=[])
    if retention.mode=="online_sketch":
        from .cam_online_history_sketch import sketch_init
        s["history_sketch"]=sketch_init(loop.w_projector.shape[0],loop.w_projector.shape[1],retention.seed)
    t=_SCOPE.set(s);summary=dict(records=0)
    try:
        yield summary
        rows=m["report"];slots={(r["pair_index"],r["position"]) for r in rows}
        if s["pending"] is not None or s["slots"]!=slots or len(bank)!=min(len(rows),retention.budget):
            raise RuntimeError("Incomplete actual native event replay capture")
        summary.update(records=len(bank),bank_sha256=data_sha256(bank),feature_bytes=sum(e["feature"].numel()*e["feature"].element_size() for e in bank))
        if retention.mode!="all":
            got=[t["slot"] for t in s["observed"] if tuple(t["slot"]) in s["priorities"]]
            summary.update(retention_mode=retention.mode,retention_budget=retention.budget,retention_seed=retention.seed,
                           actual_observed_events=len(rows),observed_priorities=s["observed"],retained_slots=got)
    finally:_SCOPE.reset(t)


def capture_actual_event_if_scoped(loop,read,logits,out,slot,row,context_key):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return
    from ziwago.organism.trainer_handoff import data_sha256
    m=s["mistake"];pending=m["fork"]["pending"];retention=s["retention"]
    if (pending is None or pending[0] is not out or pending[1] is not row or slot in s["slots"] or s["pending"] is not None
        or not row["error_observed"] or not row["native_event"] or not s["core"].life.training_active
        or len(s["slots"])>=1024 or (retention.mode=="all" and len(s["bank"])>=_MAX) or getattr(loop,"decoder_axis",None) is not None
        or not torch.equal(loop.decoder_input(loop.last_features),read)
        or data_sha256(logits)!=row["raw_logits_sha256"]):
        raise RuntimeError("Actual native historical event capture mismatch")
    feature=read.detach().float().cpu().clone()
    if feature.ndim!=1 or feature.shape!=(loop.d_features,) or not bool(torch.isfinite(feature).all()) or not bool(feature.norm()>0):
        raise ValueError("Actual finite eventful historical representation required")
    entry=dict(format=_FORMAT,feature=feature,feature_sha256=data_sha256(feature),
        target=int(row["target"]),tick_ids=list(row["physical_tick_ids"]),context_key=context_key,
        logits_sha256=row["raw_logits_sha256"],manifest=s["manifest"],source_sha256=s["source"],
        architecture_id=loop.architecture_id,token_ids=list(loop.token_ids))
    if retention.mode=="online_sketch":
        from .cam_online_history_sketch import projected_feature
        p=projected_feature(feature,s["history_sketch"])
        e=-torch.softmax(logits.detach().cpu().float(),dim=0);e[loop.token_to_col[row["target"]]]+=1.
        entry.update(sketch_feature=p,sketch_error=e)
    s["pending"]=(slot,entry)


def finish_event_capture_if_scoped(loop,slot,*,applied,applied_norm):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return
    from ziwago.organism.trainer_handoff import data_sha256
    if s["pending"] is None or s["pending"][0]!=slot or applied is not True or not math.isfinite(applied_norm) or applied_norm<0:
        raise RuntimeError("Native replay retention requires actual applied local write")
    _,entry=s["pending"];s["pending"]=None;s["slots"].add(slot)
    policy=s["retention"];bank=s["bank"]
    if policy.mode=="all":bank.append(entry);return
    tick=entry["tick_ids"][-1]
    if policy.mode in ("online_gram","online_sketch"):
        from .cam_online_coreset import actual_online_victim
        entry.update(retention_slot=list(slot),actual_applied_norm=float(applied_norm),retention_score=0.,
                     after_projector_sha256=data_sha256(loop.w_projector))
        observed=dict(slot=list(slot),tick=tick,feature_sha256=entry["feature_sha256"],target=entry["target"],
                      applied_norm=float(applied_norm),score=0.,after_projector_sha256=entry["after_projector_sha256"],union=None)
        if policy.mode=="online_sketch":
            from .cam_online_history_sketch import add_actual_direction,choose_sketch_victim
            sketch=s["history_sketch"];add_actual_direction(sketch,entry["sketch_feature"],entry["sketch_error"])
            observed.update(sketch_prefix_sha256=data_sha256(sketch["total"]),sketch_count=sketch["n"],
                            sketch_feature_sha256=data_sha256(entry["sketch_feature"]),sketch_error_sha256=data_sha256(entry["sketch_error"]))
        s["observed"].append(observed);prior=s["priorities"]
        if len(bank)>=policy.budget:
            if policy.mode=="online_sketch":victim,receipt=choose_sketch_victim(sketch,list(bank)+[entry],policy.budget)
            else:victim,receipt=actual_online_victim(loop,bank,entry)
            observed["union"]=receipt
            if victim==len(bank):return
            old=bank.pop(victim);del prior[tuple(old["retention_slot"])]
        bank.append(entry);prior[slot]=(0.,-tick)
        bank.sort(key=lambda e:e["tick_ids"][0])
        return
    score=applied_norm if policy.mode=="delta" else float(tick) if policy.mode=="recent" else s["random"].random()
    priority=(score,-tick);prior=s["priorities"]
    entry.update(retention_slot=list(slot),actual_applied_norm=float(applied_norm),retention_score=float(score),
                 after_projector_sha256=data_sha256(loop.w_projector))
    s["observed"].append(dict(slot=list(slot),tick=tick,feature_sha256=entry["feature_sha256"],
        target=entry["target"],applied_norm=float(applied_norm),score=float(score),after_projector_sha256=entry["after_projector_sha256"]))
    if len(bank)>=policy.budget:
        victim=min(prior,key=prior.get)
        if priority<=prior[victim]:return
        del prior[victim]
        # Exactly one current owner entry; never retain an extra full bank.
        bank[:]=[e for e in bank if tuple(e["retention_slot"])!=victim]
    bank.append(entry);prior[slot]=priority
    bank.sort(key=lambda e:e["tick_ids"][0])


def _protected(core):
    from ziwago.organism.trainer_handoff import data_sha256
    state=core.export_runtime_state()
    for k in ("w_projector","last_features","last_token_error","last_loss","total_updates"):
        state["spiking_language_loop"].pop(k,None)
    return data_sha256(state)


def _validate_bank(loop,source,bank,expected):
    from ziwago.organism.trainer_handoff import data_sha256
    if type(bank) is not list or not 1<=len(bank)<=_MAX or data_sha256(bank)!=expected:
        raise ValueError("Exact observed native replay bank required")
    previous=-1
    for e in bank:
        if (type(e) is not dict or e.get("format")!=_FORMAT or e.get("architecture_id")!=loop.architecture_id
            or e.get("token_ids")!=list(loop.token_ids) or e.get("source_sha256")!=source
            or type(e.get("target")) is not int or e["target"] not in loop.token_to_col
            or type(e.get("tick_ids")) is not list or not e["tick_ids"]
            or any(type(t) is not int for t in e["tick_ids"]) or e["tick_ids"]!=list(range(e["tick_ids"][0],e["tick_ids"][-1]+1))
            or e["tick_ids"][0]<=previous):
            raise ValueError("Invalid native historical receipt identity")
        x=e["feature"]
        if (type(x) is not torch.Tensor or x.dtype!=torch.float32 or x.device.type!="cpu" or x.shape!=(loop.d_features,)
            or not bool(torch.isfinite(x).all()) or not bool(x.norm()>0) or data_sha256(x)!=e["feature_sha256"]):
            raise ValueError("Native historical feature bytes differ")
        previous=e["tick_ids"][-1]


def _losses(loop,bank):
    # Current projector reads old actual representations, not current live
    # cortical observations. No physical tick/eligibility is created here.
    features=torch.stack([r["feature"] for r in bank])
    cols=torch.tensor([loop.token_to_col[r["target"]] for r in bank])
    logits=features@loop.w_projector
    loss=-torch.log_softmax(logits,dim=-1)[torch.arange(len(bank)),cols]
    return loss,dict(loss=float(loss.mean()),correct=int((logits.argmax(-1)==cols).sum()),count=len(bank))


def apply_projector_replay(core,*,policy,expected_bank_sha256,anchor_sha256,source_sha256,disposable=False):
    from .cam_stepwise import _identity
    from .cam_mistake_projector import _SCOPE as mistake
    from .cam_meta_projector import _SCOPE as meta
    from .cam_axis_credit import _SCOPE as axis
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop;bank=getattr(loop,"cam_event_replay_bank",None)
    if (type(policy) is not ReplayPolicy or disposable is not True or any(x.get() is not None for x in (_SCOPE,mistake,meta,axis))
        or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256 or core._evaluation_depth or core.life.training_active
        or getattr(loop,"decoder_axis",None) is not None or loop.w_projector.device.type!="cpu" or loop.w_projector.dtype!=torch.float32
        or getattr(loop,"projector_optimizer","sgd")!="sgd" or getattr(loop,"projector_weight_decay",0.)!=0.
        or not getattr(loop,"projector_updates_enabled",True) or not loop.learning_enabled or loop.mode!="normal"):
        raise ValueError("Exact idle disposed native readout replay owner required")
    require_quiescent_prediction_credit(loop,"historical native readout replay")
    from .cam_replay_codec import resolve_event_bank
    bank=resolve_event_bank(loop,source_sha256,bank,expected_bank_sha256)
    if policy.budget>len(bank) or bank[-1]["tick_ids"][-1]>int(core.chemistry.tick):
        raise ValueError("Native readout replay budget/time source invalid")
    protected=_protected(core);clock=int(core.chemistry.tick);start_updates=loop.total_updates
    start_W=loop.w_projector.detach().clone();start_loss,start_summary=_losses(loop,bank)
    remaining=list(range(len(bank)));rng=random.Random(policy.seed);rng.shuffle(remaining);used={};rows=[]
    for _ in range(policy.budget):
        losses,_=_losses(loop,bank)
        if policy.mode=="uniform":i=remaining[0]
        elif policy.mode=="recent":i=max(remaining,key=lambda j:(bank[j]["tick_ids"][-1],-j))
        elif policy.mode=="error":i=max(remaining,key=lambda j:(float(losses[j]),-j))
        else:i=max(remaining,key=lambda j:(float(losses[j])/math.sqrt(1.+used.get(bank[j]["target"],0)),-j))
        remaining.remove(i);e=bank[i];used[e["target"]]=used.get(e["target"],0)+1
        before=loop.w_projector.detach().clone()
        result=loop.learn_batch(e["feature"].unsqueeze(0),[e["target"]],token_ids=list(loop.token_ids),task_modulation=policy.gain)
        if result["updated"]!=1 or result["per_position"][0]["mesh_credit_event_ticks"]!=0:
            raise RuntimeError("Historical projector-only native update failed")
        receipt=result["per_position"][0]
        rows.append(dict(index=i,target=e["target"],source_tick_ids=e["tick_ids"],feature_sha256=e["feature_sha256"],
            pre_historical_loss=float(losses[i]),actual_native_loss=receipt["loss"],actual_applied_norm=receipt["readout_applied_delta_norm"],
            projector_after_sha256=data_sha256(loop.w_projector),physical_ticks=0,mesh_credit_event_ticks=0))
        if int(core.chemistry.tick)!=clock or not bool(torch.isfinite(loop.w_projector).all()):
            raise RuntimeError("Historical projector replay advanced actual physical time")
    _,end_summary=_losses(loop,bank)
    if loop.total_updates-start_updates!=policy.budget or _protected(core)!=protected or data_sha256(bank)!=expected_bank_sha256:
        raise RuntimeError("Historical readout replay changed non-projector owner state")
    return dict(mode=policy.mode,budget=policy.budget,gain=policy.gain,seed=policy.seed,rows=rows,start=start_summary,end=end_summary,
                physical_ticks=0,actual_projector_updates=policy.budget,start_projector=start_W.tolist(),
                start_projector_sha256=data_sha256(start_W),end_projector_sha256=data_sha256(loop.w_projector),
                protected_exact=True,bank_sha256=expected_bank_sha256)
