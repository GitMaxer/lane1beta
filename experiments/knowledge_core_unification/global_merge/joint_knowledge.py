"""One real ExperienceCore read; keep conditional branches, no dense D² tensor.

Purple provides the already-qualified batch trajectory of each alternative.
Orange's conservative pairwise contraction is applied lazily to those same
branches. No second owner, duplicate M, new source authority or native hook.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import fsum
import numpy as np
from ..hkb.alternatives import _parse
from ..hkb.contract import LABELS, INDEX, Query, encode, decode, require, MAX_READ_BYTES
from ..purple_vsa2_experience_joint_p106.experience_joint import ExperienceJointFrame,read as read_branches

@dataclass(frozen=True)
class JointKnowledge:
    source:ExperienceJointFrame
    # (branch identity, propagated explicit full-strength independent facets)
    factorized:tuple
    @property
    def execution_permitted(self):return False
    @property
    def status(self):return self.source.frame.status
    @property
    def marginal(self):return self.source.frame.marginals
    def pair(self,left,right):
        require(left in INDEX and right in INDEX and left!=right,"distinct known facets")
        if self.status!="inferred_alternatives" or not self.source.frame.branches:return None
        result=np.zeros((3,3));factors=dict(self.factorized)
        require(abs(fsum(b.mass for b in self.source.frame.branches)-1.)<=1e-12,"branch mass")
        for b in self.source.frame.branches:
            p=dict(b.components);x=p.get(left);y=p.get(right)
            if x is None or y is None:return None
            x,y=np.asarray(x,float),np.asarray(y,float)
            if (np.count_nonzero(x>1e-12)>1 and np.count_nonzero(y>1e-12)>1
                    and (b.dependence!="independent" or not {left,right}<=set(factors.get(b.identity,())))):
                return None
            result+=b.mass*np.outer(x,y)
        return tuple(tuple(map(float,row)) for row in result)
    def wire(self):
        raw=encode(dict(version="ukc.joint-knowledge.v1",source=decode(self.source.wire(),MAX_READ_BYTES),
                        factorized=self.factorized,authority="inferred_candidate_only",execution_permitted=False))
        require(len(raw)<=MAX_READ_BYTES,"generated joint frame budget")
        return raw

def read(core,packet,view64,program,path,**options):
    source=read_branches(core,packet,view64,program,path,**options)
    if source.frame.status!="inferred_alternatives":return JointKnowledge(source,())
    require(source.frame.packet_sha==sha256(packet).hexdigest() and source.frame.theta==program.digest
            and source.frame.path==path and program.current(),"pinned trajectory")
    choices=_parse(packet);laws={law.name:law for law in program.laws}
    rows=[]
    for b in source.frame.branches:
        mass,dep,raw=choices[b.identity];q=Query.parse(raw)
        require(mass==b.mass and dep==b.dependence,"branch declaration mismatch")
        factors={i for i,_ in q.micro if abs(q.cue64[i])==1.0}
        for op in path:
            law=laws[op];mapping={i//3:j//3 for i,j in zip(law.source,law.destination,strict=True)}
            factors={mapping[i] for i in factors if i in mapping}
        known={label for label,_ in b.components}
        rows.append((b.identity,tuple(LABELS[i] for i in sorted(factors) if LABELS[i] in known)))
    require(core.digest()==source.generation and program.current(),"joint generation changed")
    return JointKnowledge(source,tuple(rows))
