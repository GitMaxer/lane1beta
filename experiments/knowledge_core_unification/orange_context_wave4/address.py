"""One authoritative UKC ledger, source-only multidimensional CA3 address.

This detached contract never asks KnowledgeCore for an answer or output
direction. A query binds only explicitly witnessed input spans. Role labels
are supplied observations, not an emergent parser.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
from knowledge_core import KnowledgeCore, Cue


def _name(x):
    return type(x) is str and 0 < len(x) <= 256


@dataclass(frozen=True)
class Span:
    cue: Cue
    start: int
    end: int


@dataclass(frozen=True)
class Request:
    scope: str
    raw: bytes
    focus: str
    spans: tuple[Span, ...]

    @property
    def query_id(self):
        return sha256(self.raw).hexdigest()


@dataclass(frozen=True)
class Address:
    scope: str
    focus: str
    axes: tuple[tuple[str, str], ...]

    @property
    def digest(self):
        return sha256(json.dumps(
            ["orange-context-v1", self.scope, self.focus, self.axes],
            ensure_ascii=False, separators=(",", ":")
        ).encode()).hexdigest()


@dataclass(frozen=True)
class Qualification:
    status: str
    address: Address | None = None
    proof: tuple = ()
    execution_permitted: bool = False
    input_proof: tuple = ()


class AddressAuthority:
    """Projection of current source authority, never a second ledger.

    Axis schema is immutable per adapter. By default all core roles must be
    visible, preventing partial query from silently widening CA3 selection.
    Explicit subset schemas permit only a unique fully qualified source row
    variant; hidden roles never enter the address or returned geometry.
    """

    def __init__(self, core: KnowledgeCore, axes: tuple[str, ...] | None = None, *, input_binding=None):
        if type(core) is not KnowledgeCore:
            raise ValueError("exact KnowledgeCore owner required")
        axes = core.roles if axes is None else axes
        if (type(axes) is not tuple or not 2 <= len(axes) <= len(core.roles)
                or len(set(axes)) != len(axes)
                or tuple(r for r in core.roles if r in axes) != axes):
            raise ValueError("ordered fixed core-role axes required")
        if input_binding is not None:
            from bpe_input import BPEInputAuthority
            if type(input_binding) is not BPEInputAuthority or axes != input_binding.axes:
                raise ValueError("exact source-bound BPE schema required")
        self._core = core
        self._axes = axes
        self._input_binding = input_binding

    @property
    def core(self):
        return self._core

    @property
    def axes(self):
        return self._axes

    @property
    def input_epoch(self):
        return 0 if self._input_binding is None else self._input_binding.epoch

    def native_ids(self, req: Request):
        """Legacy controlled bytes or exact BPE source-only receipt."""
        if self._input_binding is None:
            return tuple(req.raw)
        b = self._input_binding.bind(req)
        if b.status != "bound":
            raise ValueError("unqualified native source ids")
        return b.ids

    def qualify(self, req: Request, *, use_index: bool = True) -> Qualification:
        if type(use_index) is not bool:
            raise ValueError("invalid index mode")
        if len(self.core.witnesses.events) != sum(self.core.epochs.values()):
            return Qualification("unscoped_source_mutation")
        if (type(req) is not Request or not _name(req.scope) or req.focus not in self.axes
                or type(req.raw) is not bytes or not 0 < len(req.raw) <= 65536
                or type(req.spans) is not tuple or len(req.spans) != len(self.axes)):
            return Qualification("invalid_request")
        try:
            req.raw.decode("utf8", "strict")
            if any(type(s) is not Span or type(s.cue) is not Cue or
                   type(s.start) is not int or type(s.end) is not int or
                   not 0 <= s.start < s.end <= len(req.raw) for s in req.spans):
                return Qualification("invalid_span")
            by_role = {s.cue.role: s for s in req.spans}
            if set(by_role) != set(self.axes):
                return Qualification("missing_or_duplicate_axis")
            input_proof = ()
            if self._input_binding is not None:
                bound = self._input_binding.bind(req)
                if bound.status != "bound":
                    return Qualification(bound.status)
                input_proof = bound.proof
            end = 0
            for s in sorted(req.spans, key=lambda x: x.start):
                c = s.cue
                if s.start < end or not _name(c.identity) or (self._input_binding is None and req.raw[s.start:s.end].decode("utf8") != c.identity):
                    return Qualification("invalid_literal_span")
                end = s.end
                if c.query_id != req.query_id or not self.core._cue_valid(req.scope, c):
                    return Qualification("unqualified_input_cue")
                self.core.anchors.index(c.identity)
        except (ValueError, KeyError, TypeError, UnicodeError):
            return Qualification("invalid_source")
        address = Address(req.scope, req.focus, tuple((r, by_role[r].cue.identity) for r in self.axes))
        # Never call query(target_role). Inspect current whole-row variants
        # only for positive unique support, contradictions, and source proof.
        projection = dict(address.axes)
        def matches(row):
            b = dict(row[0])
            return all(b.get(k) == v for k, v in projection.items())
        proofs = []
        complete = set()
        weak = False
        neg = False
        if use_index:
            # Existing WitnessFabric posting sets are a derived candidate
            # filter, never independent truth. A cross-witness false join
            # still cannot pass the full row requalification below.
            posts = [self.core.witnesses.post.get(
                (req.scope, role, self.core.anchors.index(identity)), {}
            ) for role, identity in address.axes]
            posts.sort(key=len)
            pool = set(posts[0])
            for posting in posts[1:]:
                pool.intersection_update(posting)
                if not pool:
                    break
            occurrences = sorted(pool)
        else:
            occurrences = sorted(o for scope, o in self.core.witnesses.by_subject if scope == req.scope)
        for occurrence in occurrences:
            variants = self.core._row_variants(req.scope, occurrence)
            relevant = [row for row in variants if matches(row)]
            if not relevant:
                continue
            if len(variants) != 1:
                return Qualification("conflict")
            bindings, polarity, refs = relevant[0]
            supported = len({r[0] for r in refs}) >= 2
            if not supported:
                weak = True
                continue
            if polarity != 1:
                neg = True
                continue
            # The full row is used *only* for ambiguity refusal, never to
            # resolve an answer, create an address or construct a read vector.
            complete.add(bindings)
            proofs.extend((occurrence, tuple(r)) for r in refs)
        if neg and proofs:
            return Qualification("conflict")
        if neg:
            return Qualification("observed_negative")
        if weak:
            return Qualification("insufficient_evidence")
        if len(complete) > 1:
            return Qualification("ambiguous")
        if not proofs:
            return Qualification("unknown")
        return Qualification("observed", address, tuple(sorted(proofs)), input_proof=input_proof)
