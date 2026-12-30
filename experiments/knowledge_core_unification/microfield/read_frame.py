"""Live typed-memory read-through, not a second write ledger.

UKC binds grounded occurrences to immutable identities. TypedKnowledgeView
provides latest scoped Atlas evidence. Geometry candidate suggestions cannot
supply identity, change authority or materialize unknown/conflicting values.
"""
from dataclasses import dataclass, field
from ..hmce.schema import AXES
from .geometry import Microfield
from ..hmce.schema import Profile


def _name(x):
    if type(x)is not str or not x or len(x)>256:
        raise ValueError('bounded nonempty identifier required')
    return x


def _pin(p):
    return (p.source_id,p.revision,p.group,p.raw_sha,p.claim_sha)


def _pins(evidence):
    return tuple(sorted(set(_pin(e.pin) for e in evidence)))


@dataclass(frozen=True)
class ParameterCell:
    name: str
    status: str
    raw_status: str
    unit: str | None
    dtype: str | None
    interval: tuple | None
    groups: tuple
    pins: tuple


@dataclass(frozen=True)
class CategoryCell:
    axis: str
    label: str
    status: str
    raw_status: str
    present_groups: tuple
    absent_groups: tuple
    pins: tuple


@dataclass(frozen=True)
class MemoryFrame:
    scope: str
    role: str
    cue_receipts: tuple
    status: str
    identity: str | None = None
    anchor_digest: str | None = None
    identity_pin: tuple | None = None
    occurrences: tuple = ()
    proof: tuple = ()
    categories: tuple = ()
    parameters: tuple = ()
    group_threshold: int = 2
    checked_shortlist_hit: bool = field(default=False,compare=False)

    @property
    def execution_permitted(self):
        return False

    def category_geometry(self):
        """Transport approved categorical evidence; no uncertain/unknown fill."""
        tags={c.label:(1. if c.status=='observed' else 0.) for c in self.categories
              if c.status in ('observed','explicit_absence')}
        return Microfield.from_profile(Profile(tags))


def _axes(x):
    if type(x)is not tuple or len(x)>64 or len(set(x))!=len(x):
        raise ValueError('bounded unique field names required')
    return tuple(_name(a) for a in x)


def read_memory(bridge, scope, cues, role, *, categories=(), parameters=(), shortlist=(), min_groups=2):
    """Resolve a fresh read frame every call; never trust a shortlist as an owner.
    The independent-group threshold is a conservative local policy over
    declared provenance. It does not authenticate real-world evidence.
    """
    from typed_view import TypedKnowledgeView
    from knowledge_core import Cue
    if type(bridge)is not TypedKnowledgeView:
        raise TypeError('exact TypedKnowledgeView required')
    _name(scope);_name(role)
    if type(cues)is not tuple or not 1<=len(cues)<=16 or any(type(c)is not Cue for c in cues):
        raise ValueError('bounded exact grounded cue sequence required')
    if type(min_groups)is not int or not 1<=min_groups<=64:
        raise ValueError('bounded group threshold required')
    if type(shortlist)is not tuple or len(shortlist)>4096 or len(set(shortlist))!=len(shortlist):
        raise ValueError('bounded unique candidate identities required')
    for name in shortlist:_name(name)
    categories,parameters=_axes(categories),_axes(parameters)
    if any(a not in AXES for a in categories):
        raise ValueError('category facet not in HMCE schema')
    q=tuple((c.role,c.identity,c.witnesses,c.query_id) for c in cues)
    v=bridge.query(scope,cues,role,categories=categories,parameters=parameters)
    if v.status!='observed_with_typed_view':
        return MemoryFrame(scope,role,q,v.status,group_threshold=min_groups)
    ident=v.ukc_answer.identity
    attrs=[];cats=[]
    for name,st in v.parameters:
        status=st.status
        if status=='observed' and len(st.independent_groups)<min_groups:
            status='insufficient_evidence'
        attrs.append(ParameterCell(name,status,st.status,st.unit,st.dtype,
            st.compatible_interval if status=='observed' else None,st.independent_groups,_pins(st.evidence)))
    for axis,st in v.categories:
        for label in AXES[axis]:
            raw=st.label(label);status=raw.status
            if st.status=='unknown_schema':status='unknown_schema'
            elif st.status=='conflict' and status in ('observed','conflict'):status='conflict'
            elif status=='observed' and len(raw.present_groups)<min_groups:status='insufficient_evidence'
            elif status=='explicit_absence' and len(raw.absent_groups)<min_groups:status='insufficient_evidence'
            cats.append(CategoryCell(axis,label,status,raw.status,raw.present_groups,raw.absent_groups,_pins(raw.evidence)))
    return MemoryFrame(scope,role,q,v.status,ident,v.binding.ukc_digest,_pin(v.binding.witness),
        v.ukc_answer.occurrences,v.ukc_answer.proof,tuple(cats),tuple(attrs),min_groups,ident in shortlist)


def is_current(bridge, frame, scope, cues, role, *, categories=(), parameters=(), min_groups=2):
    """A previously returned value is current only if the exact live frame matches.
    Call again before a consumer uses stale/external data. A stale frame is not
    rescued by a geometry score or an updated numeric value alone.
    """
    if type(frame)is not MemoryFrame or frame.status!='observed_with_typed_view':
        return False
    try:
        return frame==read_memory(bridge,scope,cues,role,categories=categories,parameters=parameters,min_groups=min_groups)
    except (ValueError,TypeError,KeyError):
        return False
