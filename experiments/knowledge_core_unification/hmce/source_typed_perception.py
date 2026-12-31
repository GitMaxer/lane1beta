"""Experimental input-only typed classifier over current UKC/HMCE1 witnesses.

Training labels come from current observed UKC rows and typed atlas evidence.
The feature is *only* the registered non-target cue anchors in an ordered role
frame; the resolved answer identity vector never enters X. At inference no UKC
answer is fetched: the output is a typed proposal, never a fact/write/speech
permission. Declared groups are not externally authenticated. Fixed single-
writer evidence, no raw-text or native Flat actuation claim.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import numpy as np
from .atlas import PARAMETERS,_profile
from .geometry import Code,Classifier,unit
from .schema import AXES,Profile

@dataclass(frozen=True)
class TypedEstimate:
    status:str
    input_roles:tuple[str,...]
    profile:Profile
    @property
    def authority(self):return False
    @property
    def execution_permitted(self):return False

@lru_cache(maxsize=256)
def _frame(role):
    rng=np.random.default_rng(int.from_bytes(sha256(('HMCE-input-role-v1:'+role).encode()).digest()[:8],'little'))
    p=rng.permutation(64);s=rng.choice((-1,1),64)
    return np.frombuffer(p.astype('<i8').tobytes(),dtype='<i8'),np.frombuffer(s.astype('<i8').tobytes(),dtype='<i8')

def source_signal(core,scope,cues,answer_role):
    from knowledge_core import Cue,KnowledgeCore
    if type(core) is not KnowledgeCore or type(cues) is not tuple or not 1<=len(cues)<len(core.roles) or answer_role not in core.roles or any(type(c) is not Cue or c.role not in core.roles or c.role==answer_role for c in cues):
        raise ValueError('exact non-answer source cues required')
    by={c.role:c for c in cues}
    if len(by)!=len(cues) or len({c.query_id for c in cues})!=1 or not all(core._cue_valid(scope,c) for c in cues):
        raise ValueError('current scoped input cue receipts required')
    roles=tuple(r for r in core.roles if r in by)
    # The original immutable anchors are never changed; order is the role schema,
    # not caller argument order. Distinct slots use distinct fixed frames.
    parts=[]
    for r in roles:
        p,s=_frame(r);parts.append(core.anchors.code(by[r].identity)[p]*s)
    return roles,unit(np.sum(parts,axis=0))

# FP64 unit-normalization can change a few last bits on different BLAS/CPU
# reducers. This bound is a **refusal-only** guard, not identity equivalence,
# a positive feature match, or semantic similarity. Never merge anchors.
_CONFLICT_ULP_BOUND=16*np.finfo(np.float64).eps

class _ConflictIndex:
    """Independent signed-label conflicts at normalization-roundoff scale.

    Exact duplicate feature bytes are grouped first. A sorted coordinate
    bounds candidate searches; max component distance is checked explicitly.
    No transitive chaining: only directly close vectors supply evidence.
    """
    def __init__(self,pairs):
        rows={}
        for x,p in pairs:
            key=x.tobytes();entry=rows.setdefault(key,[x,{}]);signs=entry[1]
            for name,v in p.categories:
                if v!=.5:signs.setdefault(name,set()).add(v>.5)
        unique=list(rows.values());self.x=np.stack([r[0] for r in unique]);self.signs=[r[1] for r in unique];self.axis=int(np.argmax(np.ptp(self.x,axis=0)));self.order=np.argsort(self.x[:,self.axis],kind='stable');self.first=self.x[self.order,self.axis]
        self.bad=[]
        for x in self.x:
            signs={}
            for i in self.near(x):
                for name,values in self.signs[int(i)].items():signs.setdefault(name,set()).update(values)
            self.bad.append(frozenset(name for name,v in signs.items()if len(v)>1))
    def near(self,x):
        e=_CONFLICT_ULP_BOUND
        lo=np.searchsorted(self.first,np.nextafter(float(x[self.axis])-e,-np.inf),side='left')
        hi=np.searchsorted(self.first,np.nextafter(float(x[self.axis])+e,np.inf),side='right')
        ids=self.order[lo:hi]
        return ids[np.max(np.abs(self.x[ids]-x),axis=1)<=e]
    def categories(self,x):
        # An inference vector adjacent to a refused training direction never
        # regains the conflicting axis merely through another normalization.
        return frozenset().union(*(self.bad[int(i)]for i in self.near(x)))

class SourceTypedPerception:
    """Strictly source-trained per-role-signature heads; read-through by default."""
    def __init__(self,bridge,scope,answer_role,examples):
        from typed_view import TypedKnowledgeView
        if type(bridge) is not TypedKnowledgeView or type(examples) is not tuple or not 1<=len(examples)<=bridge.cap or answer_role not in bridge.core.roles:
            raise ValueError('exact bridge and bounded training examples required')
        self.bridge,self.scope,self.answer_role,self.examples=bridge,scope,answer_role,examples

    def _fit(self):
        rows={};seen=set()
        for cues in self.examples:
            roles,x=source_signal(self.bridge.core,self.scope,cues,self.answer_role)
            view=self.bridge.query(self.scope,cues,self.answer_role,categories=tuple(AXES),parameters=PARAMETERS)
            p=_profile(view)  # refuses unknown, conflict, multiple source occurrences
            occurrence=view.ukc_answer.occurrences[0]
            if occurrence in seen:raise ValueError('duplicate current learning occurrence')
            seen.add(occurrence);rows.setdefault(roles,[]).append((x,p))
        models={};conflicts={}
        for roles,pairs in rows.items():
            index=_ConflictIndex(pairs)
            # Never train contradictory machine-indistinguishable inputs into
            # a false consensus; independent axes remain unchanged.
            examples=[Code(x,Profile({k:v for k,v in p.categories if k not in index.categories(x)},**dict(p.fields)))for x,p in pairs]
            models[roles]=Classifier(examples);conflicts[roles]=index
        return models,conflicts

    def estimate(self,cues):
        try:roles,x=source_signal(self.bridge.core,self.scope,cues,self.answer_role)
        except (ValueError,KeyError):return TypedEstimate('input_unqualified',(),Profile())
        try:models,conflicts=self._fit()
        except (ValueError,KeyError):return TypedEstimate('training_evidence_unavailable',roles,Profile())
        if roles not in models:return TypedEstimate('unseen_role_signature',roles,Profile())
        p=models[roles].predict(x);bad=conflicts[roles].categories(x)
        tags={k:v for k,v in p.categories if k not in bad};out=Profile(tags)
        status='candidate_only' if tags else 'ambiguous_or_insufficient_support'
        return TypedEstimate(status,roles,out)
