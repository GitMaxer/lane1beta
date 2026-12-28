"""Lossless decision pruning for bounded raw sensory anchor cosine admission.

Cauchy-Schwarz upper envelope for coordinate residual + stored FP16 projection
rounding error. The original owner tensors remain the only exact source.
"""
from __future__ import annotations

import math
import torch

_PAD=1e-9
_MAX_WIDTH=2048
_MAX_ROWS=64


def _unit(v):
    if (type(v) is not torch.Tensor or v.device.type!="cpu" or v.dtype!=torch.float32
        or not 1<=v.numel()<=_MAX_WIDTH or not bool(torch.isfinite(v).all())):
        raise ValueError("Bounded finite native FP32 anchor required")
    x=v.detach().double().flatten();n=float(x.norm())
    if not math.isfinite(n) or n<=0:raise ValueError("Nonzero anchor required")
    return x/n


def _cos(a,b):
    # Match the existing exact native raw anchor cosine arithmetic.
    a=a.detach().double().flatten();b=b.detach().double().flatten()
    denom=float(a.norm()*b.norm())
    if denom<=0 or not math.isfinite(denom):return -1.
    v=float(torch.dot(a,b))/denom
    return max(-1.,min(1.,v)) if math.isfinite(v) else -1.


class CertifiedAnchorIndex:
    def __init__(self,anchors,*,fraction=.5):
        if (type(anchors) is not dict or not 1<=len(anchors)<=_MAX_ROWS
            or any(type(k) is not int or k<0 for k in anchors) or any(type(v) is not torch.Tensor for v in anchors.values())
            or type(fraction) not in (int,float) or not math.isfinite(fraction) or not .1<=fraction<=.9):
            raise ValueError("Bounded explicit sensory anchor index")
        ids=tuple(sorted(anchors));vectors=tuple(anchors[i] for i in ids)
        width=vectors[0].numel()
        if not 2<=width<=_MAX_WIDTH or any(v.numel()!=width for v in vectors):
            raise ValueError("Matched bounded anchor width required")
        self.ids=ids;self.vectors=vectors  # reference exact owner data; no full normalized copy
        self.stamps=tuple((id(v),v._version) for v in vectors)
        rank=max(1,min(width-1,int(width*fraction)))
        # Unsupervised variance ranking from actual resident raw anchor directions.
        # Accumulate in one vector pair; never hold a second dense normalized bank.
        sx=torch.zeros(width,dtype=torch.float64);sxx=torch.zeros_like(sx)
        for v in vectors:
            u=_unit(v);sx.add_(u);sxx.add_(u.square())
        variance=sxx/len(vectors)-(sx/len(vectors)).square()
        coords=sorted(range(width),key=lambda j:(-float(variance[j]),j))[:rank]
        remaining=sorted(set(range(width))-set(coords))
        self.coords=torch.tensor(coords,dtype=torch.int64);self.remaining=torch.tensor(remaining,dtype=torch.int64)
        packed=[];res=[];err=[]
        for v in vectors:
            u=_unit(v);y=u[self.coords];quant=y.half()
            packed.append(quant);res.append(float(u[self.remaining].norm()));err.append(float((y-quant.double()).norm()))
        self.projection=torch.stack(packed);self.residual=torch.tensor(res,dtype=torch.float64)
        self.round_error=torch.tensor(err,dtype=torch.float64)
        self.width=width;self.rank=rank
        self.index_bytes=sum(t.numel()*t.element_size() for t in (self.coords,self.remaining,self.projection,self.residual,self.round_error))

    def search(self,query,*,threshold,margin):
        if (type(threshold) not in (int,float) or not math.isfinite(threshold) or not 0<=threshold<=1
            or type(margin) not in (int,float) or not math.isfinite(margin) or not 0<=margin<=2):
            raise ValueError("Bounded certified admission thresholds")
        if tuple((id(v),v._version) for v in self.vectors)!=self.stamps:
            raise RuntimeError("Raw anchor changed after certificate construction")
        q=_unit(query)
        if q.numel()!=self.width:raise ValueError("Certified query width mismatch")
        qp=q[self.coords];qr=q[self.remaining]
        bound=self.projection.double()@qp + self.round_error*qp.norm() + self.residual*qr.norm()+_PAD
        ranked=sorted(range(len(self.ids)),key=lambda i:(-float(bound[i]),self.ids[i]))
        exact=[];full_calls=0;reason="all_exact";chosen=None;violation=False
        for pos,i in enumerate(ranked):
            upper=float(bound[i]);ordered=sorted(exact,key=lambda x:(-x[1],x[0]))
            best=ordered[0] if ordered else (None,-math.inf)
            runner=ordered[1][1] if len(ordered)>1 else -math.inf
            # No omitted vector can cross threshold.
            if upper<threshold and best[1]<threshold:
                reason="all_below_threshold";break
            # Exact best dominates all omitted vectors, and known competitor
            # already makes admission impossible.
            if best[1]>=threshold and upper<best[1] and runner>=best[1]-margin:
                # Equality is allowed at margin > 0, so require strict
                # violation, or an exact tie when margin=0.
                if best[1]-runner<margin or runner==best[1]:
                    reason="known_runner_reject";break
            # Every omitted contender is below both the chosen top and its
            # margin boundary. No fabricated exact runner required.
            if len(self.ids)>=2 and best[1]>=threshold and best[1]>runner and best[1]-runner>=margin and upper<best[1]-margin:
                chosen=best[0];reason="certified_margin";break
            score=_cos(query,self.vectors[i]);full_calls+=1
            if score>upper:
                # Numerical/model-domain violation must never prune on this
                # bound. Fall back to exhaustive native cosine and flag it.
                violation=True;reason="bound_violation_exact_fallback";break
            exact.append((self.ids[i],score))
        else:
            reason="all_exact"
        if violation:
            exact=[(eid,_cos(query,v)) for eid,v in zip(self.ids,self.vectors)];full_calls+=len(self.ids)
        if reason in ("all_exact","bound_violation_exact_fallback"):
            ordered=sorted(exact,key=lambda x:(-x[1],x[0]))
            if len(ordered)>=2 and ordered[0][1]>=threshold and ordered[0][1]>ordered[1][1] and ordered[0][1]-ordered[1][1]>=margin:
                chosen=ordered[0][0]
        if len(self.ids)<2:chosen=None
        return chosen,dict(reason=reason,exact_evaluations=full_calls,distinct_exact_scores=len(exact),bound_evaluations=len(self.ids),
            eligible=len(self.ids),evaluated_scores=sorted(exact,key=lambda x:(-x[1],x[0])),
            upper_bounds=[(self.ids[i],float(bound[i])) for i in ranked],index_bytes=self.index_bytes,
            rank=self.rank,width=self.width,bound_violation=violation,coords=self.coords.tolist())
