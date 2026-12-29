"""Detached actual DG competitive learning; no production hook.

A TRAIN-only canonical winner set is observed on the native common prefix.
Update the weakest target / strongest rival after a verified physical tick.
Optional historical-input nullspace protects prefix linear scores.
"""
from __future__ import annotations
from contextlib import contextmanager
import math
import torch

MODES=("native","free","protected","random_subspace","wrong_protected")


def basis(inputs):
    if (type(inputs) is not torch.Tensor or inputs.dtype!=torch.float64 or inputs.device.type!="cpu"
        or inputs.ndim!=2 or not 1<=inputs.shape[0]<=128 or not 8<=inputs.shape[1]<=2048
        or not bool(torch.isfinite(inputs).all())):
        raise ValueError("Bounded observed prefix required")
    _,s,Vh=torch.linalg.svd(inputs,full_matrices=False)
    rank=int((s>max(1e-10,float(s[0])*1e-9)).sum())
    return Vh[:rank].T.contiguous()


def margin_update(W,thresh,ec,target,Q,*,margin=.25,max_row=.2):
    if (type(W) is not torch.Tensor or W.dtype!=torch.float32 or W.device.type!="cpu" or W.ndim!=2
        or type(thresh) is not torch.Tensor or thresh.dtype!=torch.float32 or thresh.shape!=(W.shape[0],)
        or type(ec) is not torch.Tensor or ec.dtype!=torch.float32 or ec.shape!=(W.shape[1],)
        or type(target) is not tuple or not 1<=len(target)<W.shape[0] or len(set(target))!=len(target)
        or any(type(i) is not int or not 0<=i<W.shape[0] for i in target)
        or type(Q) is not torch.Tensor or Q.dtype!=torch.float64 or Q.ndim!=2 or Q.shape[0]!=W.shape[1]
        or not bool(torch.isfinite(W).all() and torch.isfinite(thresh).all() and torch.isfinite(ec).all() and torch.isfinite(Q).all())
        or not 0<margin<=1 or not 0<max_row<=1):
        raise ValueError("Bounded native DG margin update required")
    scores=(ec[None,:]@W.T-thresh[None,:]).flatten()
    p=min(target,key=lambda i:(float(scores[i]),i))
    rivals=[i for i in range(len(scores)) if i not in target]
    n=max(rivals,key=lambda i:(float(scores[i]),-i))
    gap=float(scores[p]-scores[n])
    d=ec.double()
    if Q.shape[1]:d=d-Q@(Q.T@d)
    norm=float(d.norm())
    # Exact constrained two-row minimum-norm margin direction with row cap.
    proj=float(ec.double()@d)
    step=0. if gap>=margin or norm<1e-10 or proj<=1e-10 else min(max_row/norm,(margin-gap)/(2*proj))
    delta=(d*step).float()
    result=W.clone()
    result[p]+=delta;result[n]-=delta
    post=(ec[None,:]@result.T-thresh[None,:]).flatten()
    return result,dict(positive=p,negative=n,pre_gap=gap,post_pair_gap=float(post[p]-post[n]),
                       row_norm=float(delta.double().norm()),direction_norm=norm,step=step,
                       delta=delta.tolist())


@contextmanager
def dg_margin_trial(owner,*,families,start,stop,mode,seed=0,disposable=False):
    from .cam_ca3_auto_writer import _SCOPE
    from .cam_ca3_dose import _SCOPE as dose
    from .cam_ca3_subspace import _SCOPE as subspace
    from .cam_ca3_information import _SCOPE as info
    from ziwago.organism.trainer_handoff import data_sha256
    outer=_SCOPE.get()
    if (disposable is not True or mode not in MODES or outer is None or outer["owner"] is not owner
        or outer["policy"].mode!="native" or outer["rows"] or owner.tick_n!=0 or owner.n_stored!=0
        or any(s.get() is not None for s in (dose,subspace,info)) or type(families) is not tuple
        or len(families)!=len(outer["schedule"]) or not 2<=start<stop<=len(families)
        or tuple(families[:start])!=tuple(range(start)) or any(type(i) is not int or i<0 for i in families)
        or any(i>=start for i in families[start:stop]) or type(seed) is not int
        or owner.w_ec_dg.dtype!=torch.float32 or owner.w_ec_dg.device.type!="cpu"
        or owner.cfg.neurogenesis_period<=len(families)):
        raise ValueError("Explicit fresh physical TRAIN-only DG trial required")
    rows=[];prefix=[];targets=[];prefix_W=None;prefix_inputs=None;Q=None;valid=None;wrong=None
    last_W=data_sha256(owner.w_ec_dg)
    def observe(input_,out):
        nonlocal prefix_W,prefix_inputs,Q,valid,wrong,last_W
        t=len(rows)
        if (outer["pending"] is not None or len(outer["rows"])!=t+1 or owner.tick_n!=t+1
            or owner.n_stored!=t+1 or owner._ach!=.8 or owner.adenosine!=0.
            or data_sha256(owner.w_ec_dg)!=last_W or any(s.get() is not None for s in (dose,subspace,info))):
            raise ValueError("Exactly one actual native DG observation required")
        receipt=outer["rows"][-1]
        if (data_sha256(input_)!=receipt["input_sha256"] or data_sha256(owner.w_ca3)!=receipt["after_auto_sha256"]):
            raise ValueError("Mismatching actual input or writer")
        ec=owner.encode_ec(input_[None,:],ach=.8)
        gate=.5*(1.+owner.theta_osc())*(.5+.5*.8)
        gated=ec*(.6+.4*gate)
        dg=owner.dg_code(gated,track_usage=False)
        raw=(torch.relu(owner.dg_to_ca3_sparse(dg))*(.5+.5*float(torch.tensor(.8)))).flatten()
        if (not torch.equal(gated,out.ec_gated) or not torch.equal(dg,out.dg)
            or data_sha256(owner._binarize(raw))!=receipt["code_sha256"]):
            raise RuntimeError("DG reconstruction mismatches actual physical event")
        ec=gated.flatten();winner=tuple(dg.flatten().nonzero().flatten().tolist())
        result=dict(tick=t+1,family=families[t],mode=mode,ec=ec.tolist(),ec_sha256=data_sha256(ec),
                    dg=winner,dg_sha256=data_sha256(dg),writer_code_sha256=receipt["code_sha256"],
                    pre_W_sha256=last_W,reason="outside_curriculum",update=None,target=None,prefix_score_drift=0.)
        if t<start:
            prefix.append(ec.detach().clone());targets.append(winner)
            if t==start-1:
                prefix_W=owner.w_ec_dg.clone()
                prefix_inputs=torch.stack(prefix).double();Q=basis(prefix_inputs)
                valid={i for i,v in enumerate(targets) if targets.count(v)==1}
                eligible=sorted(set(families[start:stop])&valid)
                wrong={i:eligible[(j+1)%len(eligible)] for j,i in enumerate(eligible)} if len(eligible)>1 else {}
                result["basis_rank"]=Q.shape[1]
                if mode=="random_subspace":
                    g=torch.Generator().manual_seed(seed)
                    Q=torch.linalg.qr(torch.randn(Q.shape,generator=g,dtype=torch.float64),mode="reduced").Q
                result["basis"]=Q.tolist()
        elif start<=t<stop:
            family=families[t]
            result["reason"]="ambiguous_canonical" if family not in valid else "no_distinct_control" if family not in wrong else "eligible"
            if result["reason"]=="eligible" and mode!="native":
                target=targets[wrong[family] if mode=="wrong_protected" else family]
                q=Q if mode!="free" else Q[:,:0]
                candidate,detail=margin_update(owner.w_ec_dg,owner.dg_thresh,ec,target,q)
                drift=float(((candidate.double()-prefix_W.double())@prefix_inputs.T).abs().max())
                if mode in ("protected","wrong_protected") and drift>2e-5:
                    raise RuntimeError("Historical linear score protection failed")
                owner.w_ec_dg.copy_(candidate)
                result.update(update=detail,target=target,prefix_score_drift=drift)
        last_W=data_sha256(owner.w_ec_dg)
        result["post_W_sha256"]=last_W
        rows.append(result)
    yield observe,rows
    if len(rows)!=len(families):raise RuntimeError("Incomplete native physical DG trial")
