"""Shared Wave15A ExperienceCore adapter: no separate predicate fact owner.

Lexical index is derived, source-pinned candidate geometry only. All observed
affordance facts and independently grounded event facts are committed through
the same existing ExperienceCore.revise. A live role gate never guesses a
world identity from text. The caller supplies an actual current Atlas receipt
for the query orientation; even a qualified grammatical candidate cannot
override this receipt or make an inferred fact writable.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from ..global_merge.experience_core import ExperienceCore,UnifiedFrame
from ..hkb.body import _receipt
from ..hkb.contract import Observation,Query,require
from ..hkb.superposition import Memory
from .predicate_grounding import Owner,Candidate,grounded_frame,GroundedFrame


class CoreGrounding(Owner):
    """Cold generation-pinned derived reader; sole owner is ExperienceCore."""
    def __init__(self,core,*,width=256,seed=17791,predicates=("affordance","sense")):
        require(type(core) is ExperienceCore and width in (256,512),"shared core and basis required")
        self.core=core;self.width=width;self.seed=seed;self.predicates=tuple(sorted(predicates))
        self.entries={};self.source_bindings={}
        self._generation=None;self._derived_body=None;self._derived_memory=None
        self._refresh()

    def _refresh(self):
        current=self.core.digest()
        if self._generation!=current:
            _,body=self.core.views()
            require(all(p in body.roles for p in self.predicates),"shared predicate inventory")
            m=Memory.acquire(body,self.predicates,width=self.width,seed=self.seed)
            require(self.core.digest()==current,"core changed during derived view")
            self._derived_body=body;self._derived_memory=m;self._generation=current

    @property
    def body(self):
        self._refresh();return self._derived_body

    @property
    def memory(self):
        self._refresh();return self._derived_memory

    def _commit_write(self,packet,expected_prior):
        b=self.body
        row=Observation.parse(packet,b.parameters)
        prior=b._active.get(row.source)
        if prior is None:
            require(expected_prior is None and row.revision==0,"new observed source CAS")
        else:
            require(type(expected_prior)is int and expected_prior==prior[0].revision,
                    "exact source CAS required")
        change,=self.core.revise((packet,),expected_digest=self._generation)
        self._refresh();return change

    def _commit_revoke(self,receipt):
        self._refresh()
        change,=self.core.revise(revocations=(receipt,),expected_digest=self._generation)
        self._refresh();return change

    def read(self,cue,*,flat=False):
        before=self.core.digest()
        result=super().read(cue,flat=flat)
        return result if self.core.digest()==before else Candidate("stale")


@dataclass(frozen=True)
class MentionWitness:
    position: int
    identity: str
    receipt: tuple


@dataclass(frozen=True)
class RoleRead:
    owner_generation: str
    status: str
    hypothesis: GroundedFrame
    trajectory: UnifiedFrame | None=None
    execution_permitted: bool=False


def read(core,grounding,grammar,views,packet,view64,program,path,*,clause,witness):
    require(type(core)is ExperienceCore and type(grounding)is CoreGrounding
            and grounding.core is core and type(clause)is int and clause in (0,1)
            and type(witness)is MentionWitness,"shared grounded read boundary")
    generation=core.digest()
    frame=grounded_frame(grammar,grounding,views)
    def finish(status,trajectory=None):
        require(core.digest()==generation,"source generation changed during role read")
        return RoleRead(generation,status,frame,trajectory)
    if frame.status!="candidate":return finish("predicate_unqualified")
    q=Query.parse(packet)
    if len(q.orientations)!=1:return finish("ambiguous_orientation")
    o=q.orientations[0];b=grounding.body
    roles=b.roles.get(o.predicate)
    if roles is None or (o.from_role,o.to_role) not in (roles,roles[::-1]):
        return finish("unknown_orientation")
    index=roles.index(o.from_role)
    if witness.position!=frame.qualified_roles[clause][index] or witness.identity!=o.identity:
        return finish("role_witness_mismatch")
    p=witness.receipt
    if type(p)is not tuple or len(p)!=5:return finish("unqualified_witness")
    entry=b._active.get(p[0])
    if entry is None or _receipt(entry[0])!=p:return finish("unqualified_witness")
    row=entry[1]
    if ((row.scope,row.context,row.time,row.predicate)!=(q.scope,q.context,q.time,o.predicate)
        or (row.left,row.right)[index]!=o.identity):
        return finish("role_witness_mismatch")
    if row.present!=(frame.qualified_polarity[clause]>0):
        return finish("polarity_witness_mismatch")
    f=core.read(packet,view64,program,path,predicates=grounding.predicates,
                width=grounding.width,seed=grounding.seed)
    return finish(f.status,f)
