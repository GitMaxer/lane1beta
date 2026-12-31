"""Whole-interpretation, low-rank tensor read over HKB-04 frozen laws.

A branch is a conditioned *inference*, never a witness.  One or two full
distributed vectors plus masses describe the mixture.  A second-order moment
is contracted only when requested and only for supported pairwise dependence.
No D x D tensor, target ID, or new fact authority is stored.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import math
import numpy as np

from ..hkb.alternatives import _parse
from ..hkb.contract import decode, encode, require, INDEX, MAX_READ_BYTES
from ..hkb.navigation_frame import navigate_read
from ..hkb.superposition import Memory, basis
from ..hkb.trajectory import Program, travel


@dataclass(frozen=True)
class Branch:
    identity: str
    mass: float
    dependence: str
    mask: int
    factorized_mask: int
    vector: bytes

    def probabilities(self, label):
        i = INDEX[label]
        if not (self.mask >> i & 1):
            return None
        z = np.frombuffer(self.vector, dtype="<f8")
        p = basis(len(z))[:, 3*i:3*i+3].T @ z
        require(np.all(np.isfinite(p)) and min(p) >= -1e-8
                and abs(p.sum()-1.) <= 1e-8, "invalid branch simplex")
        p = np.maximum(0., p)
        p[p < 1e-12] = 0.
        return p / p.sum()


@dataclass(frozen=True)
class CorrelatedFrame:
    query_sha: str
    atlas: str
    memory: str
    theta: str
    status: str
    path: tuple
    navigation: bytes
    branches: tuple = ()
    refusals: tuple = ()
    execution_permitted: bool = False

    def marginal(self, label):
        """Return an inferred marginal, not a witnessed value."""
        require(label in INDEX, "known HMCE facet required")
        p = [b.probabilities(label) for b in self.branches]
        if not p or any(v is None for v in p):
            return None
        return tuple(map(float, sum(b.mass*v for b,v in zip(self.branches,p,strict=True))))

    def pair(self, left, right):
        """Lazy pairwise tensor contraction. Unknown dependence fails closed.

        If a branch has two genuinely soft marginals and dependence is unknown,
        the product is not justified. A deterministic coordinate needs no
        independence assumption. A declared factorization is only used for
        full-strength explicit cue facets and remains a model assumption.
        Both distinct facets must be supported in every alternative; positive mass is never silently discarded.
        """
        require(left in INDEX and right in INDEX and left != right,
                "distinct known HMCE facets required")
        result = np.zeros((3,3))
        if not self.branches:
            return None
        for b in self.branches:
            p,q = b.probabilities(left),b.probabilities(right)
            if p is None or q is None:
                return None
            factorized = b.factorized_mask >> INDEX[left] & 1 and b.factorized_mask >> INDEX[right] & 1
            if (np.count_nonzero(p)>1 and np.count_nonzero(q)>1
                    and (b.dependence != "independent" or not factorized)):
                return None
            result += b.mass*np.outer(p,q)
        return tuple(tuple(map(float,row)) for row in result)

    def geometry_bytes(self):
        return sum(len(b.vector)+len(encode([b.identity,b.mass,b.dependence,hex(b.mask),hex(b.factorized_mask)]))
                   for b in self.branches)

    def wire(self):
        # Serialize complete branch vectors for a future reader, with factual
        # and inferred lanes explicit; execution always denied.
        return encode(dict(version="orange.correlated-trajectory.v1",
            query_sha=self.query_sha,atlas=self.atlas,memory=self.memory,theta=self.theta,
            status=self.status,path=self.path,navigation=decode(self.navigation,MAX_READ_BYTES),
            branches=[dict(id=b.identity,mass=b.mass,dependence=b.dependence,
                           inferred_mask=hex(b.mask),factorized_mask=hex(b.factorized_mask),vector=b.vector.hex())
                      for b in self.branches],
            refusals=self.refusals,execution_permitted=False))


def read(memory, program, packet, catalog, view64, path, *, proposal=None):
    """Use actual VASA candidate route, Atlas fact lane, and HKB frozen laws.

    Each branch separately passes the same current source and trajectory gate.
    No successful branch is exposed if another positive-mass branch failed.
    """
    require(type(memory) is Memory and type(program) is Program,
            "typed memory/program")
    choices = _parse(packet)
    me, pe = memory.owner._atlas.epoch, program.calibration._atlas.epoch
    atlas = catalog.digest()
    nav = navigate_read(memory.owner, packet, catalog, view64, proposal=proposal)
    route = decode(nav.route)["semantic_spaces"]["status"]
    branches, refused = [], []
    status = route
    if not memory.current() or not program.current():
        status="stale"
    elif not memory.content_current() or not program.content_current():
        status="interference"
    elif route == "routed":
        for ident,(mass,dep,q) in sorted(choices.items()):
            t = travel(memory,program,q,path)
            # Query hashes differ between interpretations; witnessed fields
            # and every source receipt must remain exactly equal.
            common = replace(t.facts, evidence=replace(t.facts.evidence,
                             query_sha=nav.joint.facts.evidence.query_sha))
            require(common == nav.joint.facts,"inconsistent observed fact lane")
            if t.status != "inferred":
                refused.append((ident,t.status))
                continue
            z = np.zeros(memory.width)
            mask = 0
            h = basis(memory.width)
            for label,p in t.inferred:
                i=INDEX[label]; mask |= 1<<i
                z += h[:,3*i:3*i+3] @ np.asarray(p)
            # A declaration of independence concerns only explicitly
            # supplied cue facets, not all other soft knowledge in M.
            # A full-strength cue permits a *model-conditional* product,
            # never a claim that the native joint prior is known.
            factors = {i for i,_ in t.query.micro if abs(t.query.cue64[i]) == 1.0}
            laws = {law.name: law for law in program.laws}
            for op in path:
                law = laws[op]
                mapping = {i//3:j//3 for i,j in zip(law.source,law.destination,strict=True)}
                factors = {mapping[i] for i in factors if i in mapping}
            fact_mask = sum(1<<i for i in factors) & mask
            branches.append(Branch(ident,mass,dep,mask,fact_mask,z.astype("<f8").tobytes()))
        status="uncertain" if refused else "inferred"
        if refused:
            branches=[]
        elif branches:
            require(abs(math.fsum(b.mass for b in branches)-1.) <= 1e-12,
                    "invalid mass conservation")
    require(me == memory.owner._atlas.epoch and pe == program.calibration._atlas.epoch
            and atlas == catalog.digest() == nav.atlas_digest,
            "source generation changed during read")
    return CorrelatedFrame(sha256(packet).hexdigest(),atlas,memory.generation,
                           program.digest,status,path,nav.wire(),tuple(branches),
                           tuple(refused))


def current(memory,program,packet,catalog,view64,path,prior,*,proposal=None):
    return (type(prior) is CorrelatedFrame and memory.current() and program.current()
            and memory.content_current() and program.content_current()
            and prior==read(memory,program,packet,catalog,view64,path,proposal=proposal))
