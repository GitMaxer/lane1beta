"""Low-rank exact gradient-Gram coreset of actual historical SLL readout events.

No global BPTT, synthetic gradients, or new source features. The gradient here
is only the local native projector proposal before its actual sequential write.
"""
from __future__ import annotations
import math,random
import torch

@torch.no_grad()
def gradient_gram(X,W,targets):
    if (type(X) is not torch.Tensor or type(W) is not torch.Tensor or X.ndim!=2 or W.ndim!=2 or X.shape[1]!=W.shape[0]
        or not 1<=len(X)<=128 or not 1<=W.shape[1]<=65536 or X.dtype!=torch.float32 or W.dtype!=torch.float32
        or X.device.type!="cpu" or W.device.type!="cpu" or not bool(torch.isfinite(X).all() and torch.isfinite(W).all())
        or type(targets) is not torch.Tensor or targets.dtype!=torch.long or targets.shape!=(len(X),)
        or bool(((targets<0)|(targets>=W.shape[1])).any())):
        raise ValueError("Exact bounded local readout gradient geometry")
    # Match the actual local native float32 softmax and error construction.
    logits=torch.stack([x@W for x in X]);e=-torch.softmax(logits,dim=1);e[torch.arange(len(X)),targets]+=1.
    xf=X.double();ef=e.double()
    return (xf@xf.T)*(ef@ef.T),e,logits

def objective(K,selected,budget):
    n=len(K);mask=torch.full((n,),-budget/n,dtype=torch.float64)
    if selected:mask[torch.tensor(selected,dtype=torch.long)]+=1.
    return float((mask@K@mask).clamp_min(0.))

def select_coreset(K,budget,*,refinement=4):
    if (type(K) is not torch.Tensor or K.dtype!=torch.float64 or K.ndim!=2 or K.shape[0]!=K.shape[1]
        or not 1<=len(K)<=128 or not bool(torch.isfinite(K).all()) or not torch.allclose(K,K.T,rtol=0.,atol=1e-10)
        or type(budget) is not int or not 1<=budget<=len(K) or type(refinement) is not int or not 0<=refinement<=8):
        raise ValueError("Exact bounded gradient Gram selection")
    n=len(K);chosen=[];remain=set(range(n));initial=[]
    for k in range(1,budget+1):
        # Greedy representative prefix; exact residual via the factored Gram.
        mask=torch.full((n,),-k/n,dtype=torch.float64)
        if chosen:mask[chosen]+=1.
        residual=K@mask
        costs=2*residual+K.diag()
        i=min(remain,key=lambda j:(float(costs[j]),j));chosen.append(i);remain.remove(i)
        initial.append(objective(K,chosen,k))
    before=objective(K,chosen,budget);swaps=[]
    # Fixed cardinality local exact swap descent using incremental Gram costs.
    for _ in range(refinement):
        mask=torch.full((n,),-budget/n,dtype=torch.float64);mask[chosen]+=1.
        residual=K@mask;old=objective(K,chosen,budget)
        a,b=min(((i,j) for i in chosen for j in remain),key=lambda p:(float(2*(residual[p[1]]-residual[p[0]])+K[p[0],p[0]]+K[p[1],p[1]]-2*K[p[0],p[1]]),p)) if remain else (None,None)
        if a is None:break
        candidate=[i for i in chosen if i!=a]+[b];new=objective(K,candidate,budget)
        if not new<old-1e-12:break
        chosen=candidate;remain.remove(b);remain.add(a);swaps.append(dict(removed=a,added=b,before=old,after=new))
    selected=tuple(sorted(chosen))
    return selected,dict(greedy_objective=before,final_objective=objective(K,list(selected),budget),greedy_prefix_objective=initial,swaps=swaps)

@torch.no_grad()
def apply_gradient_coreset(core,*,mode,budget,seed,reference_W,reference_sha256,anchor_sha256,source_sha256,bank_sha256,disposable=False):
    from .cam_stepwise import _identity
    from .cam_projector_replay import _protected
    from .cam_replay_codec import resolve_event_bank
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop
    if (mode not in ("uniform","error","gram","dual_gram") or disposable is not True or _identity(core)!=anchor_sha256 or source_sha256!=runtime_source_sha256()
        or core.life.training_active or core._evaluation_depth or not loop.learning_enabled or loop.mode!="normal"
        or getattr(loop,"decoder_axis",None) is not None or getattr(loop,"projector_optimizer","sgd")!="sgd"
        or getattr(loop,"projector_weight_decay",0.)!=0. or not getattr(loop,"projector_updates_enabled",True)
        or type(reference_W) is not torch.Tensor or reference_W.shape!=loop.w_projector.shape or data_sha256(reference_W)!=reference_sha256
        or type(seed) is not int or not 0<=seed<=2**32-1):
        raise ValueError("Exact disposable local source gradient coreset")
    require_quiescent_prediction_credit(loop,"historical gradient coreset")
    bank=resolve_event_bank(loop,source_sha256,loop.cam_event_replay_bank,bank_sha256)
    if type(budget) is not int or not 1<=budget<=min(64,len(bank)) or bank[-1]["tick_ids"][-1]>int(core.chemistry.tick):
        raise ValueError("Actual historical coreset budget/source clock")
    X=torch.stack([e["feature"] for e in bank]);cols=torch.tensor([loop.token_to_col[e["target"]] for e in bank],dtype=torch.long)
    W=loop.w_projector.detach().clone();K,E,logits=gradient_gram(X,W,cols);Kr,Er,_=gradient_gram(X,reference_W,cols)
    # Normalize each anchor by its trace to prevent the larger local update
    # scale from dominating the two-anchor selection metric.
    dual=K/K.diag().sum().clamp_min(1e-30)+Kr/Kr.diag().sum().clamp_min(1e-30)
    selection=None
    if mode=="uniform":
        ids=list(range(len(bank)));random.Random(seed).shuffle(ids);ids=tuple(sorted(ids[:budget]))
    elif mode=="error":
        losses=-torch.log_softmax(logits,dim=1)[torch.arange(len(X)),cols];ids=tuple(sorted(sorted(range(len(X)),key=lambda i:(-float(losses[i]),i))[:budget]))
    else:ids,selection=select_coreset(K if mode=="gram" else dual,budget)
    start=dict(current=objective(K,list(ids),budget),reference=objective(Kr,list(ids),budget),dual=objective(dual,list(ids),budget))
    clock=int(core.chemistry.tick);updates=loop.total_updates;protected=_protected(core);rows=[]
    for i in ids:
        e=bank[i]
        result=loop.learn_batch(e["feature"].unsqueeze(0),[e["target"]],token_ids=list(loop.token_ids),task_modulation=1.)
        rr=result["per_position"][0]
        if result["updated"]!=1 or rr["mesh_credit_event_ticks"]!=0 or int(core.chemistry.tick)!=clock:
            raise RuntimeError("Historical native local coreset replay failed")
        rows.append(dict(index=i,target=e["target"],source_ticks=e["tick_ids"],feature_sha256=e["feature_sha256"],actual_loss=rr["loss"],
            actual_applied_norm=rr["readout_applied_delta_norm"],after_W_sha256=data_sha256(loop.w_projector),physical_ticks=0,mesh_credit_event_ticks=0))
    if _protected(core)!=protected or loop.total_updates-updates!=budget or data_sha256(bank)!=bank_sha256:
        raise RuntimeError("Native coreset changed non-readout owner")
    return dict(mode=mode,budget=budget,seed=seed,ids=ids,selection=selection,objective=start,current_gram_sha256=data_sha256(K),
        reference_gram_sha256=data_sha256(Kr),dual_gram_sha256=data_sha256(dual),gram_bytes=(K.numel()+Kr.numel()+dual.numel())*8,
        hypothetical_full_gradient_bytes=len(X)*W.numel()*4,start_W=W.tolist(),end_W_sha256=data_sha256(loop.w_projector),
        physical_ticks=0,actual_projector_updates=budget,protected_exact=True,rows=rows)
