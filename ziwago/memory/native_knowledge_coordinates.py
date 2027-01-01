"""Opt-in NKB2 structural coordinate view of the existing NKB1 owner.

No duplicate fact store, token/answer input, parser or write authority. A
recomposed coordinate is a *hypothesis*, not a newly acquired fact. GOA here
is local directional geometry, separate from BLUE's wave/lane scheduler.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from threading import RLock
from weakref import WeakKeyDictionary, ref

import numpy as np

from .native_knowledge_core import NativeKnowledgeCore, HarmonicCode, Activation, ROLES, PAIRS, digest, frozen, integer, number, unit
from .native_knowledge_port import Lane, knowledge_session


_BINDINGS = WeakKeyDictionary()
_BIND_LOCK = RLock()


def _seal(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _reference(a):
    return [a.role, a.key, a.revision, a.page_sha, a.event, a.field_sha]


def _orientation_pin(examples, context, rb, ob, revision, epoch):
    return _seal([[[ _reference(a) for a in (e.origin,e.destination,e.relation,e.context)] for e in examples],
                  _reference(context), digest(rb), digest(ob), revision, epoch])


@dataclass(frozen=True)
class RoleAddress:
    role: str
    key: str
    revision: int
    page_sha: str
    event: str
    field_sha: str
    issuer: object


@dataclass(frozen=True, eq=False)
class CoordinateLease:
    addresses: tuple[RoleAddress, ...]
    h: HarmonicCode
    bank_revision: int
    context_epoch: int
    lineage: str
    issuer: object


@dataclass(frozen=True)
class DirectionExample:
    origin: RoleAddress
    destination: RoleAddress
    relation: RoleAddress
    context: RoleAddress


@dataclass(frozen=True, eq=False)
class LocalOrientation:
    """Derived low-rank operator; no durable factual membership."""
    examples: tuple[DirectionExample, ...]
    relation_basis: np.ndarray
    object_basis: np.ndarray
    context: RoleAddress
    bank_revision: int
    context_epoch: int
    issuer: object
    operator_sha: str

    @property
    def operator_bytes(self):
        return self.relation_basis.nbytes + self.object_basis.nbytes


class CoordinateView:
    """Exclusive caller-local view, tied to the exact live owner and bank.

    Addresses are live page/role/receipt references, never detached authority.
    A restored bank requires a new view and fresh addresses. A lease is valid
    for one unchanged bank revision + context epoch; a write or view close
    invalidates it. This is a cooperative in-process fence, not authentication
    against arbitrary Python mutation or proof of a physical source event.
    """
    def __init__(self, owner, bank: NativeKnowledgeCore, *, context_limit=8):
        if not isinstance(bank, NativeKnowledgeCore) or owner is None:
            raise ValueError('live owner and NKB1 bank required')
        if owner.moe_cortex.n_columns != bank.zones:
            raise ValueError('owner topology mismatch')
        limit = integer(context_limit, 1)
        owner_ref = ref(owner)
        self._owner, self._bank = owner, bank
        self._geometry_pin = self._geometry()
        with _BIND_LOCK:
            prior = _BINDINGS.get(bank)
            if prior is not None and prior() is not owner:
                raise ValueError('bank already bound to another owner; restore explicitly')
            _BINDINGS[bank] = owner_ref
        self._issuer = object()
        self._context_limit = limit
        self._closed = False
        self._epoch = 0
        self._last_tick = -1
        self._recent = ()  # only references, no alternative memory vectors

    def _geometry(self):
        b = self._bank
        maps = [[(sha256(h.tobytes()).hexdigest(), sha256(v.tobytes()).hexdigest())
                 for h, v in pair] for pair in b.operator.maps]
        return _seal([b.VERSION, b.layout.roles, b.layout.width, maps])

    def _guard(self, owner=None, bank=None):
        if self._closed or (owner is not None and owner is not self._owner) or (bank is not None and bank is not self._bank):
            raise ValueError('closed or foreign coordinate scope')
        if self._geometry() != self._geometry_pin:
            raise ValueError('coordinate layout/operator drift')

    def close(self):
        self._guard()
        self._closed = True
        self._recent = ()

    def _page(self, key):
        p = next((p for p in self._bank.pages if p.key == key), None)
        if p is None:
            raise ValueError('unknown page')
        return p

    def address(self, key, role):
        self._guard()
        if role not in ROLES or not isinstance(key, str):
            raise ValueError('typed role and key required')
        p = self._page(key)
        f = p.payload[p.layout.slices[ROLES.index(role)]]
        return RoleAddress(role, p.key, p.revision, p.fingerprint, p.event, digest(f), self._issuer)

    def infer_address(self, role, cue, *, threshold=.2, margin=.05):
        """Finite cosine lookup; refuse ambiguous provenance, never average.
        A typed caller supplies the cue. No lexical recognition is claimed.
        """
        self._guard()
        if role not in ROLES:
            raise ValueError('unknown role')
        threshold, margin = number(threshold, -1, 1), number(margin, 0, 2)
        i = ROLES.index(role)
        u = unit(cue)
        if u.shape != (self._bank.layout.roles[i],):
            raise ValueError('cue shape')
        rows = sorted(((float(u @ p.payload[p.layout.slices[i]]), p.key) for p in self._bank.pages), reverse=True)
        if not rows or rows[0][0] < threshold or (len(rows)>1 and rows[0][0]-rows[1][0] <= margin):
            return None
        return self.address(rows[0][1], role)

    def infer_coordinate(self, cue, *, threshold=.2, margin=.05):
        """Batched typed cleanup without an enduring secondary vector index.

        Temporary storage is only N×64, independent of 256/512D page width.
        All three typed hits must pass before any lease is created.
        """
        self._guard()
        if not isinstance(cue,HarmonicCode) or cue.layout != self._bank.layout:
            raise ValueError('incompatible typed cue')
        threshold, margin = number(threshold,-1,1), number(margin,0,2)
        revision = self._bank.revision
        pages=self._bank.pages
        if not pages:
            return None
        matrix=np.stack([p.payload[:64] for p in pages])
        found=[]
        for i,role in enumerate(ROLES):
            v=matrix[:,self._bank.layout.slices[i]] @ cue.fields[i]
            j=int(np.argmax(v));best=float(v[j])
            second=float(np.max(np.delete(v,j))) if len(v)>1 else -np.inf
            if best<threshold or best-second<=margin:
                return None
            p=pages[j];f=p.payload[p.layout.slices[i]]
            found.append(RoleAddress(role,p.key,p.revision,p.fingerprint,p.event,digest(f),self._issuer))
        if self._bank.revision != revision:
            raise ValueError('memory changed during typed cleanup')
        return self.compose(*found)

    def _field(self, a, role):
        self._guard()
        if not isinstance(a, RoleAddress) or a.issuer is not self._issuer or a.role != role:
            raise ValueError('foreign or wrong role address')
        p = self._page(a.key)
        f = p.payload[p.layout.slices[ROLES.index(role)]]
        if (p.revision, p.fingerprint, p.event, digest(f)) != (a.revision, a.page_sha, a.event, a.field_sha):
            raise ValueError('stale page address')
        return f

    def remember_context(self, a, tick):
        """Explicit ephemeral context update, not source acquisition."""
        self._field(a, 'context')
        tick = integer(tick)
        if tick <= self._last_tick:
            raise ValueError('replayed temporal context')
        self._last_tick = tick
        self._recent = (*self._recent, (tick, a))[-self._context_limit:]
        self._epoch += 1

    def context(self):
        self._guard()
        # Do not silently resurrect past context after a page correction.
        for _, a in self._recent:
            self._field(a, 'context')
        return self._recent

    def reset_context(self):
        self._guard()
        self._recent = ()
        self._epoch += 1  # retain monotonic time across reset

    def compose(self, object_address, relation_address, context_address):
        """Assemble a 64-real-coordinate hypothesis, never append a row."""
        self._guard()
        revision, epoch = self._bank.revision, self._epoch
        addresses = (object_address, relation_address, context_address)
        fields = tuple(self._field(a, role) for a, role in zip(addresses, ROLES, strict=True))
        h = HarmonicCode(self._bank.layout, fields)  # preserve exact float32 bytes
        lineage = _seal([self._geometry_pin, [_reference(a) for a in addresses]])
        if (revision,epoch) != (self._bank.revision,self._epoch):
            raise ValueError('coordinate changed while composing')
        return CoordinateLease(addresses, h, revision, epoch, lineage, self._issuer)

    def validate(self, lease, *, owner=None, bank=None):
        self._guard(owner, bank)
        if (not isinstance(lease, CoordinateLease) or lease.issuer is not self._issuer
                or lease.bank_revision != self._bank.revision or lease.context_epoch != self._epoch):
            raise ValueError('stale or foreign coordinate lease')
        q = self.compose(*lease.addresses)
        if (q.bank_revision != lease.bank_revision or q.context_epoch != lease.context_epoch
                or q.lineage != lease.lineage or q.h.layout != lease.h.layout
                or q.h.fingerprint != lease.h.fingerprint):
            raise ValueError('coordinate lineage mismatch')
        return q.h

    def fit_orientation(self, examples, *, rank=4):
        """Fit a local signed relation→object-displacement map from explicit
        FIT evidence only. No global rotation of canonical h. Examples should
        be independently acquired and prequalified by the caller; this method
        checks live provenance, not truth of a supplied relation annotation.
        """
        self._guard()
        revision, epoch = self._bank.revision, self._epoch
        ex = tuple(examples)
        rank = integer(rank, 1)
        if not 2 <= len(ex) <= self._bank.capacity or rank > min(self._bank.layout.roles[:2]):
            raise ValueError('insufficient fit or rank')
        if any(not isinstance(e, DirectionExample) for e in ex) or len(set(ex)) != len(ex):
            raise ValueError('distinct direction examples required')
        contexts = [self._field(e.context, 'context') for e in ex]
        if any(e.context != ex[0].context for e in ex) or any(not np.array_equal(c, contexts[0]) for c in contexts):
            raise ValueError('local orientation cannot mix contexts')
        X = np.stack([self._field(e.relation, 'relation') for e in ex]).astype(float)
        D = np.stack([self._field(e.destination, 'object').astype(float)-self._field(e.origin, 'object') for e in ex])
        norms = np.linalg.norm(D, axis=1)
        if np.any(norms <= 1e-8):
            raise ValueError('zero displacement')
        D /= norms[:,None]
        # Ridge with fixed regularization. SVD compresses the signed map,
        # never reconstructs/changes the canonical coordinates of M.
        W = np.linalg.solve(X.T@X + .05*np.eye(X.shape[1]), X.T@D)
        U,S,V = np.linalg.svd(W, full_matrices=False)
        r = min(rank, int(np.sum(S > 1e-7)))
        if not r:
            raise ValueError('no directional evidence')
        rb, ob = frozen(U[:,:r]*S[:r]), frozen(V[:r])
        if (revision,epoch) != (self._bank.revision,self._epoch):
            raise ValueError('geometry changed during fit')
        return LocalOrientation(ex, rb, ob, ex[0].context, revision, epoch, self._issuer, _orientation_pin(ex, ex[0].context, rb, ob, revision, epoch))

    def orientation_score(self, frame, origin, destination, relation, context):
        """Signed directional alignment in a context-local learned operator.
        This is a derived score, not proof or knowledge acquisition.
        """
        self._guard()
        if (not isinstance(frame, LocalOrientation) or frame.issuer is not self._issuer
                or frame.bank_revision != self._bank.revision or frame.context_epoch != self._epoch):
            raise ValueError('stale or foreign orientation')
        if (frame.relation_basis.ndim != 2 or frame.object_basis.ndim != 2
                or frame.relation_basis.shape[0] != self._bank.layout.roles[1]
                or frame.object_basis.shape != (frame.relation_basis.shape[1], self._bank.layout.roles[0])
                or frame.operator_sha != _orientation_pin(frame.examples, frame.context, frame.relation_basis, frame.object_basis, frame.bank_revision, frame.context_epoch)):
            raise ValueError('orientation geometry mismatch')
        self._field(context, 'context')
        if context != frame.context:
            raise ValueError('orientation outside local context')
        delta = self._field(destination,'object').astype(float)-self._field(origin,'object')
        n = np.linalg.norm(delta)
        if n <= 1e-8:
            raise ValueError('zero displacement')
        predicted = self._field(relation,'relation').astype(float) @ frame.relation_basis @ frame.object_basis
        m = np.linalg.norm(predicted)
        if m <= 1e-8:
            raise ValueError('unsupported direction')
        return float(np.clip(np.dot(predicted,delta)/(m*n), -1, 1))


    def navigate(self, frame, origin, relation, context, *, candidates=None, threshold=.2, margin=.05):
        """Propose a destination among live object addresses, not a fact.

        Scope is explicit or the existing bank; no new membership. Refuse
        ambiguous/weak geometry. This is a read path from local GOA to h64.
        """
        self._field(origin, 'object')
        self._field(relation, 'relation')
        self._field(context, 'context')
        threshold, margin = number(threshold, 0, 1), number(margin, 0, 2)
        candidates = tuple(candidates) if candidates is not None else tuple(self.address(p.key,'object') for p in self._bank.pages)
        if len(set(candidates)) != len(candidates):
            raise ValueError('duplicate candidate address')
        rows = []
        for a in candidates:
            if np.array_equal(self._field(a,'object'), self._field(origin,'object')):
                continue
            rows.append((self.orientation_score(frame, origin, a, relation, context), a))
        rows.sort(key=lambda r: r[0], reverse=True)
        if not rows or rows[0][0] < threshold or (len(rows)>1 and rows[0][0]-rows[1][0] <= margin):
            return None
        return rows[0][1]


@dataclass(frozen=True, eq=False)
class RoleLaneRoute:
    zone: int
    address: RoleAddress
    lane: Lane


@dataclass(frozen=True, eq=False)
class RoleReadPlan:
    """Proposed routes only, never a native delivery or factual receipt."""
    lineage: str
    bank_revision: int
    context_epoch: int
    routes: tuple[RoleLaneRoute, ...]
    deferred: tuple[RoleAddress, ...]
    interaction_indices: tuple[int, ...]
    operator_calls: int = 0  # no interactions executed by this planner


def plan_role_read(view, lease, activation):
    """NKB2 role-local alternative to whole-page recall for a mixed lease.

    This is planning-only, NOT wired into Window: actual delivery still
    requires a native scheduling seam and a physically qualified receipt.
    Exact known fields from each authoritative page retain provenance. A
    metabolically inactive role is deferred, not silently replaced or forced.
    BLUE may consume the active pair indices; no competing sketch operator.
    """
    h=view.validate(lease);b=view._bank
    if (not isinstance(activation,Activation) or activation.issuer is not b._issuer
            or activation.revision!=b.revision or activation.source!=h.fingerprint
            or len(activation.zones)!=len(activation.weights) or len(activation.energy)!=b.zones
            or len(set(activation.zones))!=len(activation.zones) or not 1<=activation.budget<=b.zones
            or len(activation.zones)>activation.budget):
        raise ValueError('foreign or stale ZAP plan')
    weights={}
    for z,w in zip(activation.zones,activation.weights):
        if type(z) is not int or not 0<=z<b.zones or number(activation.energy[z])<b.min_energy:
            raise ValueError('unqualified active zone')
        weights[z]=number(w)
    routes=[];deferred=[];active=[]
    for i,a in enumerate(lease.addresses):
        page=view._page(a.key)
        if page.zone not in weights or weights[page.zone]<=0:
            deferred.append(a);continue
        vector=np.zeros(64,dtype=np.float32)
        vector[b.layout.slices[i]]=view._field(a,ROLES[i])
        routes.append(RoleLaneRoute(page.zone,a,Lane(page.key,ROLES[i],0,vector,weights[page.zone])))
        active.append(i)
    view.validate(lease)
    pair_indices=tuple(k for k,(i,j) in enumerate(PAIRS) if i in active and j in active)
    return RoleReadPlan(lease.lineage,lease.bank_revision,lease.context_epoch,tuple(routes),tuple(deferred),pair_indices)


@dataclass(frozen=True)
class CoordinateReadReceipt:
    """Only detached observation, deliberately no Session.learn_observed."""
    lineage: str
    source: str
    windows: tuple
    ambiguous: bool


@contextmanager
def coordinate_session(owner, bank, view, lease, **options):
    """Read-only hypothesis path through the existing actual post-CA3 port.

    The mutable native session is not yielded. There is no acquisition API.
    Receipt list fills only after the actual native request closes.
    """
    h = view.validate(lease, owner=owner, bank=bank)
    before = bank.fingerprint()
    result = []
    with knowledge_session(owner, bank, h, **options) as session:
        view.validate(lease, owner=owner, bank=bank)
        yield result
    view.validate(lease, owner=owner, bank=bank)
    if bank.fingerprint() != before:
        raise RuntimeError('coordinate read changed authoritative bank')
    result.append(CoordinateReadReceipt(lease.lineage, h.fingerprint, tuple(session.windows), session.ambiguous))
