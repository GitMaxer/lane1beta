"""Detached single-clause typed orientation from a paired spectral learner.

Absolute sign is NOT identified by pair parity. An independent, externally
observed actor-slot anchor cohort is mandatory, followed by separate
calibration including unknown scope. Inference uses only observed numeric
token views and two externally typed ordered single-token mention spans.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from hashlib import sha256
import json
import numpy as np
from . import role_orientation as ro


def _sha(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _pin(x):
    if type(x) is not str or len(x)!=64 or any(c not in "0123456789abcdef" for c in x):raise ValueError("source digest")
    return x


def span_view(tokens,spans):
    """Same 24D last-context-token view as pair learner; no voice tag."""
    x=np.asarray(tokens,dtype=float)
    if x.ndim!=2 or x.shape[1]!=64 or not 2<=len(x)<=32 or not np.isfinite(x).all() or np.max(np.abs(x))>1e6:
        raise ValueError("finite bounded token view")
    if type(spans) not in (tuple,list) or len(spans)!=2:return None
    if any(type(s) not in (tuple,list) or len(s)!=2 or any(type(v) is not int for v in s) for s in spans):return None
    (a,b),(c,d)=spans
    if not 0<=a<b<c<d<=len(x) or b-a!=1 or d-c!=1:return None
    z=x[c-1];n=np.linalg.norm(z)
    if n<=1e-12:return None
    v=ro.PROJ[:,:64]@(z/n);n=np.linalg.norm(v)
    return None if n<=1e-12 else tuple(map(float,v/n))


@dataclass(frozen=True)
class PairOrientation:
    weight:tuple
    threshold:float
    support:tuple
    fit_groups:tuple
    fit_sources:tuple
    parity_sign:int
    def digest(self):return _sha(asdict(self))


def fit_pair(rows,arm="last"):
    """Fit on paired semantic relation labels only, not per-clause voice."""
    rows=tuple(rows)
    if len({r[3] for r in rows})!=len(rows):raise ValueError("duplicate pair source")
    train=[r for r in rows if r[1]>=0 and r[2][arm] is not None]
    by={}
    for group,y,feat,source in train:
        _pin(source);by.setdefault(feat[arm][0],[]).append((str(group),y,*feat[arm][1:]))
    binary={}
    def key(a,b):return (a.astype("<f8").tobytes(),b.astype("<f8").tobytes())
    for sig,v in by.items():
        labels=sorted(set(r[1] for r in v));groups={r[0] for r in v}
        if len(groups)<8 or len(labels)!=2:continue
        mapping={}
        for g,y,a,b in v:mapping.setdefault(key(a,b),set()).add(1 if y==labels[0] else -1)
        if any(len(x)!=1 for x in mapping.values()):continue
        binary[sig]=(labels,v,{k:next(iter(w)) for k,w in mapping.items()})
    if not binary:raise ValueError("no coherent paired orientation")
    ref=max(binary,key=lambda k:len(binary[k][2]));ref_map=binary[ref][2]
    targets=[]
    for sig,(labels,rr,local) in binary.items():
        overlap=sorted(set(local)&set(ref_map));agree=sum(local[k]*ref_map[k] for k in overlap)
        if len(overlap)<4 or abs(agree)!=len(overlap):continue
        align=1 if agree>0 else -1
        for g,y,a,b in rr:targets.append((g,align*(1 if y==labels[0] else -1),a,b))
    if not targets:raise ValueError("no paired context alignment")
    group_counts={g:sum(x[0]==g for x in targets) for g,*_ in targets}
    A=np.stack([r[2] for r in targets]);B=np.stack([r[3] for r in targets])
    Y=np.array([r[1] for r in targets]);weights=np.array([1/group_counts[r[0]] for r in targets])
    if A.shape[1]!=24 or B.shape!=A.shape or not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError("expected bounded 24D span evidence")
    cross=A.T@((weights*Y)[:,None]*B);ev,U=np.linalg.eigh((cross+cross.T)/2.)
    k=int(np.argmax(np.abs(ev)))
    if abs(ev[k])<=1e-10:raise ValueError("orientation lacks evidence")
    w=U[:,k];orient=1 if ev[k]>=0 else -1;aa=A@w;bb=B@w
    vals=np.unique(np.r_[aa,bb]);thresholds=(vals[:-1]+vals[1:])*.5
    def objective(t):
        correct=orient*np.where((aa-t)*(bb-t)>=0,1,-1)==Y
        margin=np.minimum(abs(aa-t),abs(bb-t))
        return (-float(np.sum(weights*correct)),-float(np.min(margin[correct])) if correct.any() else 0.,float(t))
    if not len(thresholds):raise ValueError("constant orientation")
    t=min(thresholds,key=objective)
    if -objective(t)[0]<.8*weights.sum():raise ValueError("pair orientation fit")
    support=tuple(sorted({tuple(map(float,x)) for x in np.concatenate([A,B])}))
    return PairOrientation(tuple(map(float,w)),float(t),support,
                           tuple(sorted({str(r[0]) for r in rows})),tuple(sorted(r[3] for r in rows)),orient)


@dataclass(frozen=True)
class ClauseEvidence:
    group:str
    source_sha:str
    view:tuple|None
    agent_slot:int|None

    def __post_init__(self):
        if type(self.group) is not str or not self.group:raise ValueError("declared source group")
        _pin(self.source_sha)
        if self.agent_slot is not None and (type(self.agent_slot) is not int or self.agent_slot not in (0,1)):
            raise ValueError("externally observed agent slot or unknown")
        if self.view is not None:
            v=np.asarray(self.view,dtype=float)
            if v.shape!=(24,) or not np.isfinite(v).all() or np.max(np.abs(v))>1e6:
                raise ValueError("24D context view")
            object.__setattr__(self,"view",tuple(map(float,v)))

    @classmethod
    def from_tokens(cls,group,source_sha,tokens,spans,agent_slot):
        return cls(group,source_sha,span_view(tokens,spans),agent_slot)


@dataclass(frozen=True)
class ClauseOrientation:
    pair:PairOrientation
    positive_slot:int
    radius:float|None
    margin:float|None
    anchor_pin:str
    calibration_pin:str
    calibration_coverage:float
    def digest(self):return _sha(asdict(self))
    def predict(self,tokens,spans):
        view=span_view(tokens,spans)
        status="unknown";slot=None;distance=None;margin=None
        if view is not None:
            raw,distance=_score(self.pair,view);margin=abs(raw)
            if self.radius is not None and distance<=self.radius+1e-12 and margin>=max(self.margin,1e-10)-1e-12:
                status="candidate";slot=self.positive_slot if raw>0 else 1-self.positive_slot
        return dict(status=status,agent_index=slot,patient_index=None if slot is None else 1-slot,
                    orientation_margin=margin,context_distance=distance,
                    model_pin=self.digest(),anchor_pin=self.anchor_pin,authority="candidate_only")


def _score(pair,view):
    x=np.asarray(view)
    return (float(x@np.asarray(pair.weight)-pair.threshold),
            float(np.min(np.linalg.norm(np.asarray(pair.support)-x,axis=1))))


def anchor_and_calibrate(pair,anchors,cal):
    """Resolve absolute sign on independent anchors; calibrate on fresh groups."""
    anchors,cal=tuple(anchors),tuple(cal)
    if any(type(r) is not ClauseEvidence for r in anchors+cal):raise ValueError("observed clause evidence")
    ag={r.group for r in anchors};cg={r.group for r in cal};fg=set(pair.fit_groups)
    if ag&cg or fg&(ag|cg) or len(set(pair.fit_sources+tuple(r.source_sha for r in anchors+cal)))!=len(pair.fit_sources)+len(anchors)+len(cal):
        raise ValueError("fit/anchor/cal source or group overlap")
    if any(r.agent_slot is None or r.view is None for r in anchors):raise ValueError("known observed anchor required")
    if any(len({r.group for r in anchors if r.agent_slot==j})<2 for j in (0,1)):raise ValueError("two anchor groups per role orientation required")
    votes=[]
    for r in anchors:
        z,_=_score(pair,r.view)
        if abs(z)<=1e-10:raise ValueError("ambiguous anchor orientation")
        votes.append(r.agent_slot if z>0 else 1-r.agent_slot)
    if len(set(votes))!=1:raise ValueError("inconsistent external sign anchors")
    pos=votes[0];ap=_sha([asdict(r) for r in anchors]);cp=_sha([asdict(r) for r in cal])
    known={r.group for r in cal if r.agent_slot is not None};unknown={r.group for r in cal if r.agent_slot is None}
    if len(known)<8 or len(unknown)<8 or any(len({r.group for r in cal if r.agent_slot==j})<4 for j in (0,1)):
        raise ValueError("independent positive/unknown calibration groups")
    q=[]
    for r in cal:
        if r.view is None:q.append((None,0.,np.inf));continue
        z,d=_score(pair,r.view);q.append((pos if z>0 else 1-pos,abs(z),d))
    good=[i for i,(r,(s,m,d)) in enumerate(zip(cal,q)) if r.agent_slot is not None and r.agent_slot==s]
    best=None
    group_n={g:sum(r.group==g and r.agent_slot is not None for r in cal) for g in known}
    for margin in np.quantile([q[i][1] for i in good],[0.,.05,.10,.25,.5]) if good else []:
        for radius in np.quantile([q[i][2] for i in good],[.8,.9,.95,1.]) if good else []:
            ok=[s is not None and m>=max(margin,1e-10)-1e-12 and d<=radius+1e-12 for s,m,d in q]
            if any(a and (r.agent_slot is None or s!=r.agent_slot) for a,r,(s,m,d) in zip(ok,cal,q)):continue
            coverage=sum(1/group_n[r.group] for a,r in zip(ok,cal) if a)/len(known)
            if coverage+1e-12<.8:continue
            cand=(-round(coverage,12),float(radius),-float(margin))
            if best is None or cand<best:best=cand
    return ClauseOrientation(pair,pos,None if best is None else best[1],None if best is None else -best[2],ap,cp,0. if best is None else -best[0])


def pair_fit_rows(core,groups,*,mixed=True):
    """Build paired source supervision from caller-disjoint four-name groups.

    Only this authored input fixture. Names must each be one native BPE token.
    Voice tags generate externally observed semantic relation labels, never
    enter numeric features or fit. The caller owns source group disjointness.
    """
    from .role_orientation_curriculum import TRANSFER,transfer_clause,label
    rows=[];names=set()
    for i,(group,ns) in enumerate(groups):
        if len(ns)!=4 or len(set(ns))!=4 or any(n in names or len(core.encode_text(n))!=1 for n in ns):
            raise ValueError("distinct one-token authored names")
        names.update(ns)
        c=ro.CLAUSES["fit"][i%len(ro.CLAUSES["fit"])]
        tr=TRANSFER["fit"][i%len(TRANSFER["fit"])]
        for pat in ro.KNOWN:
            x=[ns[k] for k in pat]
            for a in (False,True):
                for b in (False,True):
                    if mixed and i%2:
                        text=transfer_clause(*x[:2],*tr[:3],a)+"; "+transfer_clause(*x[2:],*tr[3:],b)+"."
                    else:
                        text=ro.clause(*x[:2],*c[:2],a,"fit",i)+"; "+ro.clause(*x[2:],*c[2:],b,"fit",i)+"."
                    ids=core.encode_text(text)
                    tokens=np.stack([core.get_vec64(t).detach().float().cpu().contiguous().numpy() for t in ids])
                    mask=np.array([core.decode_token(t).strip().isalpha() and
                                   core.decode_token(t).strip()[:1].isupper() for t in ids],bool)
                    v=ro.feature(tokens,mask,"last")
                    rows.append((str(group),label(ns,pat,a,b),{"last":v},sha256(text.encode()).hexdigest()))
    return rows
