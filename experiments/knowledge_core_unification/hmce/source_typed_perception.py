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
            exact={}
            for x,p in pairs:
                signs=exact.setdefault(x.tobytes(),{})
                for name,v in p.categories:
                    if v!=.5:signs.setdefault(name,set()).add(v>.5)
            bad={k:tuple(n for n,v in s.items() if len(v)>1)for k,s in exact.items()}
            # Never train contradictory identical inputs into a false one-label
            # consensus. Leave other independent axes/coordinates unchanged.
            examples=[Code(x,Profile({k:v for k,v in p.categories if k not in bad[x.tobytes()]},**dict(p.fields)))for x,p in pairs]
            models[roles]=Classifier(examples);conflicts[roles]=bad
        return models,conflicts

    def estimate(self,cues):
        try:roles,x=source_signal(self.bridge.core,self.scope,cues,self.answer_role)
        except (ValueError,KeyError):return TypedEstimate('input_unqualified',(),Profile())
        try:models,conflicts=self._fit()
        except (ValueError,KeyError):return TypedEstimate('training_evidence_unavailable',roles,Profile())
        if roles not in models:return TypedEstimate('unseen_role_signature',roles,Profile())
        p=models[roles].predict(x);bad=conflicts[roles].get(x.tobytes(),())
        tags={k:v for k,v in p.categories if k not in bad};out=Profile(tags)
        status='candidate_only' if tags else 'ambiguous_or_insufficient_support'
        return TypedEstimate(status,roles,out)
