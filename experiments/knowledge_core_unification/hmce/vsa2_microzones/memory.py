"""Bounded candidate memory, coarse/fine routing and masked readout.

Training groups are explicitly declared; they are not authentication. Neither
candidate margins, reconstructed microzones nor SDR bits grant source authority.
"""
from dataclasses import dataclass
import numpy as np
from .geometry import D, Geometry, Typed64, Projection, encode, frozen
from ..schema import AXES, INDEX
from ...microfield.read_frame import read_memory


def name(x):
    if type(x) is not str or not x or len(x)>256:
        raise ValueError('bounded candidate/group id required')
    return x


@dataclass(frozen=True,eq=False)
class Prototype:
    identity: str
    matrix: Typed64
    support: np.ndarray

    def __post_init__(self):
        name(self.identity)
        n=np.asarray(self.support)
        if type(self.matrix) is not Typed64 or n.shape!=(D,) or n.dtype.kind not in 'iu' or np.any(n<0) or np.any(n>4096) or np.any(n[self.matrix.known]<1):
            raise ValueError('invalid per-facet support')
        object.__setattr__(self,'support',frozen(n,np.int16))


def fit(identity, observations, *, min_groups=2):
    """Average unique observations per group, then equally across groups.

    Per-facet support gates admission; levels remain on the canonical 64-point
    lattice (ties round to nearest even). No query target is used at read time.
    """
    name(identity)
    if type(min_groups) is not int or not 1<=min_groups<=4096:
        raise ValueError('invalid declared-group threshold')
    if not isinstance(observations,(tuple,list)) or not 1<=len(observations)<=4096:
        raise ValueError('bounded nonempty training set required')
    groups={}; spec=None
    for group,m in observations:
        name(group)
        if type(m) is not Typed64 or (spec is not None and m.spec!=spec):
            raise ValueError('matching typed training matrices required')
        spec=m.spec
        key=(m.level.tobytes(),m.occupancy.tobytes(),m.reliability.tobytes(),m.known.tobytes())
        groups.setdefault(group,{})[key]=m
    gl=[];gw=[];gr=[];gm=[]
    for group in sorted(groups):
        rows=[groups[group][key] for key in sorted(groups[group])]
        k=np.stack([m.known for m in rows]); n=k.sum(0); safe=np.maximum(n,1)
        gl.append(np.sum(np.stack([m.level for m in rows])*k,0)/safe)
        gw.append(np.sum(np.stack([m.occupancy for m in rows]),0)/safe[:,None])
        gr.append(np.sum(np.stack([m.reliability for m in rows]),0)/safe)
        gm.append(n>0)
    mask=np.stack(gm); support=mask.sum(0); known=support>=min_groups
    l=np.full(D,-1,dtype=np.int16); w=np.zeros((D,spec.vertices)); r=np.zeros(D)
    l[known]=np.rint(np.sum(gl,0)[known]/support[known]).astype(np.int16)
    w[known]=np.sum(gw,0)[known]/support[known,None]
    w[known]=np.clip(w[known],0,1); w[known]/=w[known].sum(1,keepdims=True)
    r[known]=np.clip(np.sum(gr,0)[known]/support[known],0,1)
    return Prototype(identity,Typed64(spec,l,w,r,known),support)


@dataclass(frozen=True)
class Hit:
    identity: str
    score: float
    coverage: float
    overlap: int


@dataclass(frozen=True)
class Route:
    width: int
    hits: tuple
    candidate: str | None
    status: str
    coarse_count: int
    fine_count: int

    @property
    def shortlist(self):
        return tuple(h.identity for h in self.hits)

    @property
    def execution_permitted(self):
        return False


class MemoryBank:
    """Candidate bank stores one nested 512D payload, no second ledger.

    Width is selected explicitly. Cascade uses 256D as a lower bound,
    expands omitted rows that can change the fine top two, and retains ties.
    Fewer comparisons are not a latency guarantee.
    """
    def __init__(self,spec,prototypes):
        if type(spec) is not Geometry or not isinstance(prototypes,(tuple,list)) or len(prototypes)>4096:
            raise ValueError('bounded prototype bank required')
        if any(type(p) is not Prototype or p.matrix.spec!=spec for p in prototypes):
            raise ValueError('incompatible prototype schema')
        if len({p.identity for p in prototypes})!=len(prototypes):
            raise ValueError('duplicate candidate identity')
        self.spec=spec
        self._ids=tuple(p.identity for p in prototypes)
        projections=tuple(encode(p.matrix,512) for p in prototypes)
        # Stored layout is always 512D; narrow comparisons use per-axis prefix.
        self._blocks=frozen(np.stack([p.blocks for p in projections]) if prototypes else np.zeros((0,D,8)),np.float32)
        self._known=frozen(np.stack([p.known for p in projections]) if prototypes else np.zeros((0,D),dtype=bool),np.bool_)

    def projection(self,identity,width):
        if width not in (256,512):raise ValueError('width must be 256 or 512')
        i=self._ids.index(identity)
        return Projection(self.spec,width,self._blocks[i,:,:width//D],self._known[i])

    def _rank(self,query,width,indices):
        q=encode(query,width); i=np.asarray(indices,dtype=np.int64)
        if not len(i) or not q.known.any():return ()
        overlap=self._known[i]&q.known; n=overlap.sum(1); coverage=n/q.known.sum()
        # Same prefix arithmetic plus nonnegative omitted terms provide a lower bound.
        delta=self._blocks[i,:,:width//D].astype(np.float64)-q.blocks[None,:,:]
        # Reliability is transported, not an authority or distance multiplier.
        per=delta[:,:,0]**2+np.square(delta[:,:,2:4]).sum(2)
        if width==512:
            per+=np.square(delta[:,:,4:]).sum(2)
        distance=(per*overlap).sum(1)/np.maximum(n,1)
        scores=distance+1.-coverage
        return tuple(sorted((Hit(self._ids[j],float(s),float(c),int(o)) for j,s,c,o in zip(i,scores,coverage,n) if o),key=lambda h:(h.score,-h.coverage,h.identity)))

    def route(self,query,*,mode='cascade',top_k=8,min_coverage=.5,min_facets=2,min_margin=.005,max_score=.4):
        if type(query) is not Typed64 or query.spec!=self.spec:
            raise ValueError('query schema must match bank')
        if mode not in ('256','512','cascade') or type(top_k) is not int or not 1<=top_k<=4096 or type(min_facets) is not int or not 1<=min_facets<=64:
            raise ValueError('invalid routing policy')
        if not all(type(x) in (float,int) and np.isfinite(x) and 0<=x<=1 for x in (min_coverage,min_margin,max_score)):
            raise ValueError('bounded routing thresholds required')
        indices=np.arange(len(self._ids)); coarse=fine=0
        if mode=='512':
            hits=self._rank(query,512,indices); width=512; fine=len(indices)
        else:
            hits=self._rank(query,256,indices); width=256; coarse=len(indices)
            if mode=='cascade' and self.spec.vertices>3 and hits:
                kth=hits[min(top_k,len(hits))-1].score
                selected={h.identity for h in hits if h.score<=kth+1e-8}
                selected_i=[i for i,n in enumerate(self._ids) if n in selected]
                coarse_hits=hits
                hits=self._rank(query,512,selected_i);width=512;fine=len(selected_i)
                # Omitted rows whose lower bound reaches the incumbent runner-up
                # can change either the winner or the ambiguity margin.
                bound=hits[1].score if len(hits)>1 else float('inf')
                extend={h.identity for h in coarse_hits
                        if h.identity not in selected and h.score<=bound+1e-12}
                if extend:
                    more=[i for i,n in enumerate(self._ids) if n in extend]
                    hits=tuple(sorted(hits+self._rank(query,512,more),
                                      key=lambda h:(h.score,-h.coverage,h.identity)))
                    fine+=len(more)
        if not hits:return Route(width,(),None,'no_overlap',coarse,fine)
        best=hits[0]; margin=hits[1].score-best.score if len(hits)>1 else float('inf')
        status='candidate_only'
        if best.overlap<min_facets or best.coverage<min_coverage:status='insufficient_coverage'
        elif best.score>max_score:status='distance_abstain'
        elif margin<=max(min_margin,1e-8):status='ambiguous'
        return Route(width,hits,best.identity if status=='candidate_only' else None,status,coarse,fine)


@dataclass(frozen=True,eq=False)
class Readout:
    resonance64: np.ndarray
    known: np.ndarray
    sdr64: np.ndarray
    axis_coverage: tuple

    @property
    def execution_permitted(self):
        return False


def readout(query, candidate, *, active=8):
    """Masked category-local associative signal; proposed MESH interface only.

    Reserved and unknown slots never activate. Boundary ties retain all tied
    facets (may exceed active); do not arbitrarily encode a category ordering.
    D1-D7 require their existing native event qualification, not this signal.
    """
    if type(query) is not Typed64 or type(candidate) is not Projection or query.spec!=candidate.spec:
        raise ValueError('compatible typed cue and projection required')
    if type(active) is not int or not 1<=active<=64:raise ValueError('invalid SDR budget')
    q=encode(query,candidate.width); known=q.known&candidate.known
    delta=q.blocks-candidate.blocks
    distance=delta[:,0]**2+np.square(delta[:,2:]).sum(1)
    resonance=np.zeros(D); resonance[known]=np.exp(-distance[known])
    sdr=np.zeros(D,dtype=bool)
    if known.any():
        threshold=np.sort(resonance[known])[-min(active,int(known.sum()))]
        sdr=known&(resonance>=threshold-1e-8)
    areas=tuple((axis,int(sum(known[INDEX[label]] for label in labels)),len(labels)) for axis,labels in AXES.items())
    return Readout(frozen(resonance,np.float32),frozen(known,np.bool_),frozen(sdr,np.bool_),areas)


def live_read(bridge,scope,cues,role,route,*,categories=(),parameters=(),min_groups=2):
    """Always re-read live UKC/Atlas; route suggestions cannot establish identity.

    Even an abstention can provide diagnostic shortlist receipts, but no
    candidate is injected into the grounded cue or authority checks.
    """
    if type(route) is not Route:raise TypeError('exact route required')
    return read_memory(bridge,scope,cues,role,categories=categories,parameters=parameters,
                       min_groups=min_groups,shortlist=route.shortlist)
