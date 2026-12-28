"""V597: exact full-vocab fixed-competitor worst-margin sphere fit.

Training-only physical feature rows. We preserve unsupported columns exactly,
preserve supported source norms, and use both content and STOP groups.
No decoder policy change, EOS mask, answer routing or held-out fit input.
"""
from __future__ import annotations
import math
import torch

def _validate(anchor,x,labels,ids,eos):
    if (not isinstance(anchor,torch.Tensor) or not isinstance(x,torch.Tensor)
            or anchor.device.type!="cpu" or x.device.type!="cpu"
            or anchor.ndim!=2 or x.ndim!=2 or anchor.shape[0]!=x.shape[1]
            or anchor.shape[1]!=len(ids) or len(x)!=len(labels) or not len(x)
            or len(x)>4096 or len(ids)<2 or len(set(ids))!=len(ids)
            or any(type(t) is not int or t<0 for t in ids)
            or any(type(t) is not int for t in labels) or not set(labels)<=set(ids)
            or type(eos) is not int or eos not in labels or all(t==eos for t in labels)
            or not torch.is_floating_point(anchor) or not torch.is_floating_point(x)
            or not bool(torch.isfinite(anchor).all() and torch.isfinite(x).all())
            or not bool((x.norm(dim=1)>0).all())):
        raise ValueError("invalid bounded real teacher feature matrix")
    active=tuple(t for t in ids if t in set(labels))
    if len(active)>256:raise ValueError("supported-column budget")
    cmap={t:i for i,t in enumerate(ids)}
    cols=torch.tensor([cmap[t] for t in active],dtype=torch.long)
    am={t:i for i,t in enumerate(active)}
    gold=torch.tensor([am[t] for t in labels],dtype=torch.long)
    stop=torch.tensor([t==eos for t in labels],dtype=torch.bool)
    return x.double(),cols,gold,stop,active


@torch.no_grad()
def feature_geometry(anchor,x,labels,ids,eos,*,margin=.1,block=1024):
    """Necessary feasibility upper bounds, NOT proof when bounds allow a fit.

    Pair bound: if each of different labels a,b wins by m, then
    2m <= (x_i-x_j).(w_a-w_b) <= ||x_i-x_j||*(r_a+r_b).
    Row bound: m <= r_y ||x_i|| - max fixed competitor score.
    """
    if type(margin) not in (int,float) or not math.isfinite(margin) or margin<=0:
        raise ValueError("invalid required margin")
    if type(block) is not int or not 1<=block<=4096:raise ValueError("invalid block")
    xx,cols,gold,stop,active=_validate(anchor,x,labels,ids,eos)
    radius=anchor[:,cols].double().norm(dim=0)
    if not bool((radius>0).all()):raise ValueError("zero supported norm")
    absent=torch.ones(len(ids),dtype=torch.bool);absent[cols]=False
    fixed=_fixed_max(anchor,xx,absent,block)
    row_bound=radius[gold]*xx.norm(dim=1)-fixed
    dist=torch.cdist(xx,xx)
    different=gold[:,None]!=gold[None,:]
    upper=.5*dist*(radius[gold,None]+radius[gold][None,:])
    off=torch.triu(different,diagonal=1)
    pairs=[]
    for i,k in torch.nonzero(off,as_tuple=False).tolist():
        pairs.append(dict(i=i,j=k,labels=(labels[i],labels[k]),distance=float(dist[i,k]),
                          upper_bound=float(upper[i,k]),stop_content=bool(stop[i]!=stop[k])))
    pairs.sort(key=lambda r:r["upper_bound"])
    sv=torch.linalg.svdvals(xx)
    finite_rows=row_bound[torch.isfinite(row_bound)]
    return dict(rows=len(labels),dimension=x.shape[1],distinct_labels=len(active),
                rank=int((sv>max(xx.shape)*torch.finfo(xx.dtype).eps*sv.max()).sum()),
                singular_values=sv.tolist(),feature_norm_min=float(xx.norm(dim=1).min()),
                feature_norm_max=float(xx.norm(dim=1).max()),
                exact_conflicting_pairs=sum(torch.equal(xx[p["i"]],xx[p["j"]]) for p in pairs),
                impossible_pair_count=sum(p["upper_bound"]<margin-1e-8 for p in pairs),
                impossible_stop_content_pairs=sum(p["stop_content"] and p["upper_bound"]<margin-1e-8 for p in pairs),
                strongest_pair_upper_bound=pairs[0]["upper_bound"] if pairs else None,
                most_confusable_pairs=pairs[:12],
                impossible_fixed_competitor_rows=int((row_bound<margin-1e-8).sum()),
                min_fixed_competitor_upper_bound=float(finite_rows.min()) if len(finite_rows) else None,
                required_margin=margin,necessary_only=True)


def _fixed_max(anchor,xx,absent,block):
    fixed=torch.full((len(xx),),-torch.inf,dtype=torch.float64)
    for start in range(0,len(absent),block):
        stop=min(start+block,len(absent));mask=absent[start:stop]
        if bool(mask.any()):
            z=xx@anchor[:,start:stop][:,mask].double()
            fixed=torch.maximum(fixed,z.max(dim=1).values)
    return fixed


def _margins(z,gold,fixed):
    true=z.gather(1,gold[:,None]).flatten()
    others=z.masked_fill(torch.nn.functional.one_hot(gold,z.shape[1]).bool(),-torch.inf)
    return true-torch.maximum(others.max(dim=1).values,fixed)


@torch.no_grad()
def balanced_margin_sphere_fit(anchor,x,labels,ids,*,eos,margin=.1,tau=.1,ridge=.05,max_iter=48,block=1024):
    """Balanced smooth worst-violation loss, all native competitor columns.

    Average of two logsumexp hinge surrogates (content and STOP); each group
    contributes 1/2, not count-dependent. Include a zero violation candidate
    so satisfied groups do not drive unbounded margin. Projected tangent
    gradient with deterministic backtracking on each original norm sphere.
    """
    if (type(max_iter) is not int or not 1<=max_iter<=128 or type(block) is not int or not 1<=block<=4096
            or any(type(t) not in (int,float) or not math.isfinite(t) for t in (margin,tau,ridge))
            or margin<=0 or tau<=0 or ridge<0):
        raise ValueError("invalid balanced sphere objective")
    xx,cols,gold,stop,active=_validate(anchor,x,labels,ids,eos)
    original=anchor[:,cols].double()
    radius=original.norm(dim=0,keepdim=True)
    if not bool((radius>0).all()):raise ValueError("zero source norm")
    absent=torch.ones(len(ids),dtype=torch.bool);absent[cols]=False
    fixed=_fixed_max(anchor,xx,absent,block)
    def loss(w):
        ms=_margins(xx@w,gold,fixed)
        groups=[ms[~stop],ms[stop]]
        obj=sum(tau*torch.logsumexp(torch.cat((torch.zeros(1,dtype=torch.float64),(margin-g)/tau)),dim=0) for g in groups)/2
        return obj+.5*ridge*(w-original).square().sum()
    w=original.clone();initial=float(loss(w));current=initial
    accepted=0;calls=1;reason="iteration_cap"
    for _ in range(max_iter):
        with torch.enable_grad():
            v=w.detach().clone().requires_grad_();objective=loss(v);calls+=1
            g,=torch.autograd.grad(objective,v)
        tangent=g-w*(g*w).sum(dim=0,keepdim=True)/radius.square()
        if not bool(torch.isfinite(tangent).all()):raise RuntimeError("nonfinite projected gradient")
        if float(tangent.norm())<1e-9:reason="stationary";break
        for backtrack in range(24):
            trial=w-(.5**backtrack)*tangent
            n=trial.norm(dim=0,keepdim=True)
            if not bool((n>0).all()):continue
            trial*=radius/n
            val=float(loss(trial));calls+=1
            if math.isfinite(val) and val<current-1e-10:
                w=trial;current=val;accepted+=1;break
        else:reason="no_decreasing_step";break
    candidate=anchor.clone();candidate[:,cols]=w.to(anchor)
    norm_error=float((candidate[:,cols].double().norm(dim=0)-radius.flatten()).abs().max())
    if norm_error>2e-6 or current>initial or not math.isfinite(current):
        raise RuntimeError("invalid accepted source sphere")
    for start in range(0,len(ids),block):
        end=min(start+block,len(ids));mask=absent[start:end]
        if bool(mask.any()) and not torch.equal(candidate[:,start:end][:,mask].contiguous().view(torch.uint8),
                                               anchor[:,start:end][:,mask].contiguous().view(torch.uint8)):
            raise RuntimeError("unsupported fixed competitor changed")
    scores=xx@candidate[:,cols].double()
    ms=_margins(scores,gold,fixed)
    def group(mask):
        z=ms[mask]
        return dict(positions=len(z),positive=int((z>0).sum()),margin_satisfied=int((z>=margin).sum()),
                    minimum_margin=float(z.min()),mean_margin=float(z.mean()))
    return candidate,active,dict(objective="balanced_content_stop_worst_full_vocabulary_margin",
            tau=tau,required_margin=margin,ridge=ridge,loss_before=initial,loss_after=current,
            accepted_steps=accepted,objective_calls=calls,stop_reason=reason,
            max_norm_error=norm_error,unsupported_columns_preserved=int(absent.sum()),
            all_columns_present=len(ids),content=group(~stop),stop=group(stop),
            execution_permitted=False)


def exact_collision_ceiling(x,labels):
    """Readout-independent accuracy upper bound over observed exact byte groups.

    If two finite rows are byte-identical, a deterministic fixed classifier
    must emit the same raw argmax for both; best possible row correctness is
    the majority label count per group. This cannot bound unseen queries.
    """
    if (not isinstance(x,torch.Tensor) or x.device.type!="cpu" or x.ndim!=2
            or not torch.is_floating_point(x) or not len(x) or len(x)!=len(labels)
            or len(x)>4096 or not bool(torch.isfinite(x).all())
            or any(type(t) is not int or t<0 for t in labels)):
        raise ValueError("invalid exact feature collision inventory")
    groups={}
    raw=x.detach().contiguous().view(torch.uint8).reshape(len(x),-1)
    for i,t in enumerate(labels):
        key=raw[i].numpy().tobytes()
        groups.setdefault(key,[]).append((i,t))
    from collections import Counter
    ceiling=0;conflicts=[]
    for group in groups.values():
        counts=Counter(t for _,t in group);ceiling+=max(counts.values())
        if len(counts)>1:
            conflicts.append(dict(rows=tuple(i for i,_ in group),
                                  labels=tuple(sorted(counts.items())),occurrences=len(group),
                                  unavoidable_row_errors=len(group)-max(counts.values())))
    conflicts.sort(key=lambda g:(-g["occurrences"],g["rows"]))
    return dict(observed_rows=len(x),exact_feature_groups=len(groups),
                conflicting_groups=len(conflicts),conflicting_rows=sum(g["occurrences"] for g in conflicts),
                deterministic_raw_correct_upper_bound=ceiling,upper_bound_fraction=ceiling/len(x),
                conflicts=conflicts,observed_training_only=True,release_permitted=False)
