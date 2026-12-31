"""Learned ordered function-view operators over actual numeric token streams.

A bounded two-clause repeated-mention experiment; not a natural-language
parser. Training receives source-group labels for authored grammatical
orientation, not token IDs, words, mention positions, or target identities.
The learner discovers recurring numerical landmarks and a clause separator
contrast, then calibrates each ordered operator signature separately.
Ambiguous/unsupported signatures abstain rather than forcing role identity.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from collections import Counter, defaultdict
import numpy as np


def _fingerprints(x):
    v=np.asarray(x,dtype="<f4")
    if v.ndim!=2 or v.shape[1]!=64 or not 4<=len(v)<=128 or not np.isfinite(v).all():
        raise ValueError("bounded finite token views")
    if np.max(np.abs(v))>1e6 or np.min(np.linalg.norm(v,axis=1))<=1e-12:
        raise ValueError("bounded nonzero token views")
    # Exact repeated observed vector; not external identity. No tokenizer
    # address enters the model. Distinct tokens with identical views can alias.
    return tuple(sha256(row.tobytes()).hexdigest() for row in v)


@dataclass(frozen=True)
class Example:
    group: str
    source: str
    views: tuple
    # 0/1 = affirmative first/second mention agent; 2/3 = negative
    # first/second mention agent; -1 = unsupported role/scope.
    orientations: tuple

    def __post_init__(self):
        if type(self.group) is not str or not self.group or len(self.group)>256:
            raise ValueError("source group")
        if type(self.source) is not str or len(self.source)!=64 or any(c not in "0123456789abcdef" for c in self.source):
            raise ValueError("source SHA")
        if type(self.orientations) is not tuple or len(self.orientations)!=2 or any(type(x) is not int or x not in (-1,0,1,2,3) for x in self.orientations):
            raise ValueError("two observed orientation labels")
        _fingerprints(self.views)
        object.__setattr__(self,"views",tuple(tuple(map(float,row)) for row in np.asarray(self.views,dtype="<f4")))


def _mentions(fp,common):
    counts=Counter(f for f in fp if f not in common)
    eligible={f for f,n in counts.items() if n>=2}
    indices=tuple(i for i,f in enumerate(fp) if f in eligible)
    # Only the predeclared two independent entities each mentioned twice.
    if len(eligible)!=2 or len(indices)!=4 or any(counts[f]!=2 for f in eligible):
        return None
    return indices


def _middle(fp,ix):return fp[ix[1]+1:ix[2]]

def _gaps(fp,ix):return fp[ix[0]+1:ix[1]],fp[ix[2]+1:ix[3]]


def _signature(gap,common,mode):
    if mode=="length":return (str(len(gap)),)
    if mode=="full":return tuple(gap)
    if mode=="slots":
        # Preserve operator position relative to anonymous content without
        # memorizing the unseen predicate or its BPE decomposition length.
        out=[]
        for f in gap:
            v=f if f in common else "*"
            if v!="*" or not out or out[-1]!="*":out.append(v)
        return tuple(out)
    x=tuple(f for f in gap if f in common)
    if mode=="bag":return tuple(sorted(x))
    if mode=="ordered":return x
    if mode=="reversed":return tuple(reversed(x))
    raise ValueError("unknown control")


@dataclass(frozen=True)
class Prediction:
    status: str
    mentions: tuple
    orientations: tuple
    role_indices: tuple
    authority: str="candidate_only"

    @property
    def polarities(self):
        return tuple(None if o<0 else -1 if o>=2 else 1 for o in self.orientations)


@dataclass(frozen=True)
class Model:
    common: frozenset
    separators: frozenset
    signatures: tuple
    mode: str

    def _structure(self,views):
        fp=_fingerprints(views);ix=_mentions(fp,self.common)
        if ix is None:return None,None
        if sum(f in self.separators for f in _middle(fp,ix))!=1 or any(
            f in self.separators for gap in _gaps(fp,ix) for f in gap):
            return None,None
        return ix,tuple(_signature(g,self.common,self.mode) for g in _gaps(fp,ix))

    def predict(self,views):
        ix,sigs=self._structure(views)
        if ix is None:return Prediction("unknown",(),(),())
        rules=dict(self.signatures)
        orient=tuple(rules.get(s,-1) for s in sigs)
        if -1 in orient:return Prediction("unknown",ix,orient,())
        pairs=((ix[0],ix[1]),(ix[2],ix[3]))
        roles=tuple(tuple(reversed(pair)) if o%2 else pair for pair,o in zip(pairs,orient,strict=True))
        return Prediction("candidate",ix,orient,roles)


def fit(train,cal,*,mode="ordered",min_groups=6):
    train,cal=tuple(train),tuple(cal)
    if not train or not cal or len(train)+len(cal)>10000 or any(type(r)is not Example for r in train+cal):
        raise ValueError("bounded observed fit/cal")
    if set(r.group for r in train)&set(r.group for r in cal) or len({r.source for r in train+cal})!=len(train+cal):
        raise ValueError("source/group overlap")
    if type(min_groups) is not int or min_groups<3:raise ValueError("min independent groups")
    views=[(_fingerprints(r.views),r) for r in train]
    groups=defaultdict(set)
    for fp,r in views:
        for f in set(fp):groups[f].add(r.group)
    # Only categorical landmarks recurring across independent source groups;
    # every held entity is disjoint from fit, so it cannot be a memorized name.
    threshold=max(min_groups,(len({r.group for r in train})+1)//2)
    common=frozenset(f for f,g in groups.items() if len(g)>=threshold)
    middle=defaultdict(set);inside=set()
    for fp,r in views:
        ix=_mentions(fp,common)
        if ix is None or -1 in r.orientations:continue
        for f in set(_middle(fp,ix)):middle[f].add(r.group)
        inside.update(f for g in _gaps(fp,ix) for f in g)
    sep=frozenset(f for f,g in middle.items() if len(g)>=min_groups and f not in inside
                  and f in common and all(
                      fp.count(f)<=2 for fp,r in views if -1 not in r.orientations))
    # A boundary marker must carry support, not an arbitrary template word. A
    # single phrase may have several recurrent markers; require an empirically
    # unambiguous single boundary per sentence during calibration/prediction.
    # Choose the smallest stable set with maximal coverage, evaluating only
    # the structural condition on observed fit positives.
    if sep:
        scores={f:len(middle[f]) for f in sep}
        best=max(scores.values())
        sep=frozenset(f for f in sep if scores[f]==best)
        if len(sep)>4:sep=frozenset()
    base=Model(common,sep,(),mode)
    support=defaultdict(lambda:defaultdict(set))
    for fp,r in views:
        _,ss=base._structure(r.views)
        if ss is None:continue
        for s,o in zip(ss,r.orientations,strict=True):support[s][o].add(r.group)
    candidates={s:next(iter(d)) for s,d in support.items()
                if len(d)==1 and -1 not in d and len(next(iter(d.values())))>=min_groups}
    valid=defaultdict(set);bad=set()
    for r in cal:
        _,ss=base._structure(r.views)
        if ss is None:continue
        for s,o in zip(ss,r.orientations,strict=True):
            if s in candidates:
                if candidates[s]==o:valid[s].add(r.group)
                else:bad.add(s)
    rules=tuple(sorted((s,o) for s,o in candidates.items() if s not in bad and len(valid[s])>=min_groups))
    return Model(common,sep,rules,mode)


def assess(model,rows,truth_mentions):
    out=dict(known=0,unknown=0,correct=0,wrong=0,refused_known=0,accepted_unknown=0,
             refused_unknown=0,scope_correct=0,known_clauses=0,correct_clauses=0,
             refused_clauses=0,wrong_clauses=0,unknown_clauses=0,accepted_unknown_clauses=0)
    for r in rows:
        f=model.predict(r.views);known=-1 not in r.orientations
        out["known" if known else "unknown"]+=1
        exact_scope=f.mentions==truth_mentions[r.source]
        out["scope_correct"]+=int(exact_scope)
        if known:
            expected=tuple(tuple(reversed(p)) if o%2 else p for p,o in zip(
                (truth_mentions[r.source][:2],truth_mentions[r.source][2:]),r.orientations,strict=True))
            if f.status!="candidate":out["refused_known"]+=1
            elif exact_scope and f.role_indices==expected and f.orientations==r.orientations:out["correct"]+=1
            else:out["wrong"]+=1
        else:out["accepted_unknown" if f.status=="candidate" else "refused_unknown"]+=1
        for i,o in enumerate(r.orientations):
            q=f.orientations[i] if len(f.orientations)==2 and exact_scope else -1
            if o==-1:
                out["unknown_clauses"]+=1;out["accepted_unknown_clauses"]+=int(q!=-1)
            else:
                out["known_clauses"]+=1
                out["correct_clauses" if q==o else "refused_clauses" if q==-1 else "wrong_clauses"]+=1
    return out
