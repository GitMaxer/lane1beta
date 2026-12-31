"""Detached HKB. One local owner. Facts come from Atlas, predictions from sparse charts."""

from __future__ import annotations

import zlib
from collections import Counter, OrderedDict, defaultdict
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from types import MappingProxyType

from experiments.hmce.typed_atlas.typed_atlas import (
    Atlas,
    CategorySpec,
    Context,
    Event,
    EventSpec,
    IdentityWitness,
    Owner,
    ParameterSpec,
    Role,
    Source,
    Span,
)

from ..microfield.geometry import fit_attractor
from .contract import (
    LABELS,
    MAX_SAFE_INT,
    READ,
    Observation,
    Query,
    as_micro,
    decode,
    encode,
    field,
    integer,
    keys,
    name,
    require,
)
from .geometry import FORMATS, fit
from .lattice import Field
from .spatial import SpatialRead, compile_chart

_CONTEXT = ("scope", "context", "time")
_SCHEMA = "hkb.journal.v1"


def _id(scope, event):
    return sha256(encode([scope, event])).hexdigest()


def _receipt(pin):
    return pin.source_id, pin.revision, pin.group, pin.raw_sha, pin.claim_sha


@dataclass(frozen=True)
class Frame:
    query_sha: str
    status: str
    route: str
    inspected: int = 0
    events: tuple = ()
    identity: str | None = None
    anchor: str | None = None
    groups: tuple = ()
    pins: tuple = ()
    intervals: tuple = ()
    facets: tuple = ()
    version: str = READ

    @property
    def execution_permitted(self):
        return False

    def wire(self):
        return encode(asdict(self))


@dataclass(frozen=True)
class Prediction:
    """An explicitly inferred quantity. No API admits this object as evidence."""

    status: str
    codec: str
    features: tuple = ()
    pins: tuple = ()
    route: str = "deep"
    query_sha: str | None = None
    execution_permitted: bool = False


@dataclass(frozen=True)
class Navigation:
    """Up to two geometry candidates with coverage and distance. No authority."""

    status: str
    ranking: tuple = ()
    pins: tuple = ()
    execution_permitted: bool = False


@dataclass(frozen=True)
class Interaction:
    """Wire read for a future neural reader. The three channels never vote on truth."""

    query: bytes
    evidence: Frame
    prediction: Prediction
    candidates: Navigation

    def wire(self):
        return encode(
            {
                "version": "hkb.interaction.v1",
                "query": decode(self.query),
                "evidence": asdict(self.evidence),
                "prediction": asdict(self.prediction),
                "candidates": asdict(self.candidates),
                "execution_permitted": False,
            }
        )


@dataclass(frozen=True)
class Change:
    source: str
    revision: int
    operation: str
    invalidated: tuple
    active: int
    receipt: tuple


def _span(raw, key, value):
    # Canonical wire records. These labels occur only at the top level.
    marker = encode(key) + b":"
    start = raw.index(marker) + len(marker)
    literal = encode(value)
    return Span(start, start + len(literal), literal)


class KnowledgeBody:
    """Bounded single-writer body. External means caller-declared, not authenticated.

    Source and event revisions are owned by the existing typed Atlas. The postings,
    active parsed annotations and learned tables are disposable derived indexes.
    """

    def __init__(
        self,
        namespace,
        identities,
        predicates,
        parameters=(),
        *,
        codec="joint512",
        min_groups=2,
        fast_limit=8,
        deep_limit=512,
        cache_bytes=262144,
    ):
        require(
            (codec in FORMATS or codec in ("adaptive", "guarded", "certified"))
            and type(min_groups) is int
            and 2 <= min_groups <= 64,
            "codec or support threshold",
        )
        require(
            type(fast_limit) is int
            and type(deep_limit) is int
            and 1 <= fast_limit <= deep_limit <= 4096,
            "read budgets",
        )
        require(
            type(cache_bytes) is int and 0 <= cache_bytes <= 1 << 26, "cache budget"
        )
        require(
            type(identities) in (tuple, list)
            and 1 <= len(identities) <= 4096
            and len(set(identities)) == len(identities),
            "unique declared identities",
        )
        require(
            type(predicates) is dict and 1 <= len(predicates) <= 128,
            "predicate inventory",
        )
        roles = {}
        for pred, pair in predicates.items():
            require(type(pair) in (tuple, list) and len(pair) == 2, "ordered role pair")
            roles[name(pred)] = tuple(map(name, pair))
        require(
            type(parameters) in (tuple, list)
            and len(parameters) <= 64
            and all(type(x) is ParameterSpec for x in parameters)
            and len({x.axis for x in parameters}) == len(parameters),
            "numeric schema",
        )
        require(
            all(
                p.dtype != "int64"
                or -MAX_SAFE_INT <= p.minimum <= p.maximum <= MAX_SAFE_INT
                for p in parameters
            ),
            "unsafe integer schema",
        )
        self.roles = MappingProxyType(roles)
        self.parameters = MappingProxyType({s.axis: s for s in parameters})
        self._owner = Owner(name(namespace))
        self._atlas = Atlas(
            self._owner,
            categories=tuple(map(CategorySpec, _CONTEXT)),
            parameters=tuple(parameters),
            events=tuple(EventSpec(p, r, _CONTEXT) for p, r in roles.items()),
        )
        self._anchors = {
            a: self._atlas.mint(self._owner, name(a)) for a in sorted(identities)
        }
        self._codec, self._minimum = codec, min_groups
        self._fast, self._deep = fast_limit, deep_limit
        self._budget, self._used = cache_bytes, 0
        self._active = {}  # source -> (current Atlas Pin, immutable parsed annotation)
        self._postings = {}  # context + role + identity -> event -> active source count
        self._counts = {}  # event -> current witnesses, across all variants
        self._members = {}  # context -> active sources
        self._cache = OrderedDict()  # chart key -> (Chart, contributing source IDs)
        self._journal = []  # references to canonical raw packets, or revocation barriers

    @property
    def codec(self):
        return self._codec

    def _source(self, row, raw):
        require(
            row.predicate in self.roles
            and row.left in self._anchors
            and row.right in self._anchors,
            "unregistered predicate or identity",
        )
        roles, ids = [], []
        for role, key in zip(self.roles[row.predicate], ("left", "right"), strict=True):
            ident = getattr(row, key)
            a, span = self._anchors[ident], _span(raw, key, ident)
            ids.append(IdentityWitness(a, span))
            roles.append(Role(role, a, span))
        ctx = tuple(
            Context(k, str(getattr(row, k)), _span(raw, k, getattr(row, k)))
            for k in _CONTEXT
        )
        event = Event(
            _id(row.scope, row.event),
            row.predicate,
            tuple(roles),
            row.present,
            _span(raw, "event", row.event),
            ctx,
        )
        return Source(row.source, row.revision, row.group, raw, tuple(ids), (event,))

    def _keys(self, row):
        for role, identity in zip(
            self.roles[row.predicate], (row.left, row.right), strict=True
        ):
            yield row.chart_key + (role, identity)

    def _touch(self, row, delta):
        """One incidence per role and event, even with repeated witnesses."""
        chart = row.chart_key
        members = self._members.setdefault(chart, set())
        if delta == 1:
            members.add(row.source)
        else:
            members.remove(row.source)
        if not members:
            del self._members[chart]
        eid = _id(row.scope, row.event)
        self._counts[eid] = self._counts.get(eid, 0) + delta
        if not self._counts[eid]:
            del self._counts[eid]
        for key in self._keys(row):
            hits = self._postings.setdefault(key, {})
            hits[eid] = hits.get(eid, 0) + delta
            if not hits[eid]:
                del hits[eid]
            if not hits:
                del self._postings[key]

    def _dependents(self, row):
        """A conflicting revision can invalidate another context sharing an event."""
        view = self._atlas.event(self._owner, _id(row.scope, row.event))
        return {
            self._active[e.pin.source_id][1].chart_key
            for v in view.variants
            for e in v.evidence
        }

    def _invalidate(self, charts):
        for key in charts:
            for slot in (key, (*key, False), (*key, True)):
                if slot in self._cache:
                    self._used -= self._size(*self._cache.pop(slot))
        return tuple(sorted(charts))

    def write(self, packet, *, expected_prior=None):
        row = Observation.parse(packet, self.parameters)
        raw = encode(decode(packet))
        source = self._source(row, raw)
        previous = self._active.get(row.source)
        if previous:
            require(previous[1].partition == row.partition, "source changed partition")
        changes = {row.chart_key} | self._dependents(row)
        if previous:
            changes.update(self._dependents(previous[1]))
        # Atlas performs the revision CAS and stages its index before publication.
        pin = self._atlas.register(self._owner, source, expected_prior=expected_prior)
        if previous and pin is previous[0]:
            return Change(
                row.source, row.revision, "replay", (), len(self._active), _receipt(pin)
            )
        if previous:
            self._touch(previous[1], -1)
        self._active[row.source] = (pin, row)
        self._touch(row, 1)
        self._journal.append(("write", raw))
        return Change(
            row.source,
            row.revision,
            "write",
            self._invalidate(changes),
            len(self._active),
            _receipt(pin),
        )

    def revoke(self, receipt):
        require(type(receipt) is tuple and len(receipt) == 5, "receipt required")
        prev = self._active.get(name(receipt[0]))
        require(
            prev and type(receipt[1]) is int and receipt == _receipt(prev[0]),
            "stale receipt",
        )
        pin, row = prev
        changes = self._dependents(row)
        self._atlas.revoke(self._owner, pin)
        self._touch(row, -1)
        del self._active[row.source]
        self._journal.append(("revoke", receipt))
        return Change(
            row.source,
            row.revision,
            "revoke",
            self._invalidate(changes),
            len(self._active),
            receipt,
        )

    def _direction(self, q, o):
        pair = o.from_role, o.to_role
        roles = self.roles.get(o.predicate)
        if roles is None or pair not in (roles, roles[::-1]):
            return "unknown_schema"
        if o.identity not in self._anchors:
            return "ungrounded"
        if o.confidence <= 0 or q.uncertain:
            return "uncertain"
        return None

    def _members_of(self, event):
        entries = [
            self._active[e.pin.source_id] for v in event.variants for e in v.evidence
        ]
        require(
            all(self._atlas.current(self._owner, pin) for pin, _ in entries),
            "stale atlas pin",
        )
        return entries

    def _intervals(self, entries):
        rows = defaultdict(list)
        for pin, r in entries:
            for k, unit, dtype, lo, hi in r.intervals:
                rows[k, unit, dtype].append((pin.group, lo, hi))
        cells = []
        for (k, unit, dtype), values in sorted(rows.items()):
            groups = tuple(sorted({g for g, _, _ in values}))
            lo, hi = max(x[1] for x in values), min(x[2] for x in values)
            status = (
                "conflict"
                if lo > hi
                else "insufficient_evidence"
                if len(groups) < self._minimum
                else "observed"
            )
            cells.append(
                (
                    k,
                    status,
                    unit,
                    dtype,
                    (lo, hi) if status == "observed" else None,
                    groups,
                )
            )
        return tuple(cells)

    def _facets(self, entries, orientation):
        # A mixture inside one annotation differs from contradictory source
        # annotations. Never collapse the latter to neutral at the read boundary.
        claims = defaultdict(lambda: defaultdict(set))
        forward = self.roles[orientation.predicate][0] == orientation.from_role
        for pin, row in entries:
            for i, weights in row.after if forward else row.before:
                claims[i][weights].add(pin.group)
        out = []
        for i, variants in sorted(claims.items()):
            groups = tuple(sorted(set().union(*variants.values())))
            status = (
                "conflict"
                if len(variants) > 1
                else "insufficient_evidence"
                if len(groups) < self._minimum
                else "observed"
            )
            weights = next(iter(variants)) if status == "observed" else None
            out.append((LABELS[i], status, weights, groups))
        return tuple(out)

    def _read_one(self, q, o, digest, exhaustive):
        issue = self._direction(q, o)
        if issue:
            return Frame(digest, issue, "denied")
        key = (q.scope, q.context, q.time, o.predicate, o.from_role, o.identity)
        if exhaustive:
            route = "scan"
            ids = {
                _id(r.scope, r.event)
                for _, r in self._active.values()
                if key in self._keys(r)
            }
            n = len(self._active)
        else:
            ids = self._postings.get(key, {})
            n = len(ids)
            if n > self._deep:
                return Frame(digest, "budget_exhausted", "deep", n)
            route = "fast" if n <= self._fast else "deep"
        if not ids:
            return Frame(digest, "unknown", route, n)
        events, statuses, entries, targets = [], [], [], set()
        for eid in sorted(ids):
            if not exhaustive and len(entries) + self._counts[eid] > self._deep:
                return Frame(digest, "budget_exhausted", "deep", n)
            ev = self._atlas.event(self._owner, eid)
            rows = self._members_of(ev)
            if not exhaustive and len(entries) + len(rows) > self._fast:
                route = "deep"
            require(
                rows and any(key in self._keys(r) for _, r in rows),
                "posting divergence",
            )
            entries.extend(rows)
            events.append(rows[0][1].event)
            status = ev.status
            if status != "conflict" and len(ev.variants[0].groups) < self._minimum:
                status = "insufficient_evidence"
            statuses.append(status)
            if status == "observed":
                targets.add(dict(ev.variants[0].roles)[o.to_role])
        if "conflict" in statuses:
            status = "conflict"
        elif len(ids) != 1:
            status = "ambiguous"
        else:
            status = statuses[0]
        anchor = next(iter(targets)) if status == "observed" else None
        return Frame(
            digest,
            status,
            route,
            n,
            tuple(events),
            anchor.opaque_id if anchor else None,
            anchor.digest if anchor else None,
            tuple(sorted({pin.group for pin, _ in entries})),
            tuple(sorted(_receipt(pin) for pin, _ in entries)),
            self._intervals(entries) if anchor else (),
            self._facets(entries, o) if anchor else (),
        )

    def read(self, packet, *, exhaustive=False):
        q = Query.parse(packet)
        digest = sha256(q.wire()).hexdigest()
        rows = tuple(self._read_one(q, o, digest, exhaustive) for o in q.orientations)
        # No confidence shortcut. Different grounded answers or missing evidence
        # on a competing orientation require disambiguation upstream.
        if len(rows) == 1 or rows[0] == rows[1]:
            return rows[0]
        return Frame(
            digest,
            "uncertain",
            "multi",
            sum(f.inspected for f in rows),
            pins=tuple(sorted({p for f in rows for p in f.pins})),
        )

    def current(self, packet, frame):
        """Re-read. A positive freshness result does not authorize an action."""
        return (
            type(frame) is Frame
            and frame.status == "observed"
            and frame.wire()
            == self.read(packet, exhaustive=frame.route == "scan").wire()
        )

    def follow(self, packets):
        """Explicit same-scope path. Stop at the first missing or mismatched edge."""
        require(type(packets) is tuple and 1 <= len(packets) <= 8, "one to eight hops")
        frames = []
        prior = None
        for raw in packets:
            q = Query.parse(raw)
            if prior is not None:
                require(
                    q.scope == prior.scope
                    and q.time >= prior.time
                    and all(o.identity == frames[-1].identity for o in q.orientations),
                    "unwitnessed path join",
                )
            frames.append(self.read(raw))
            if frames[-1].status != "observed":
                break
            prior = q
        return tuple(frames)

    @staticmethod
    def _size(chart, sources):
        metadata = len(encode(chart.skipped)) if hasattr(chart, "skipped") else 0
        return len(chart.payload) + len(encode(sources)) + metadata

    def _fit(self, key, *, spatial_reverse=None):
        slot = key if spatial_reverse is None else (*key, spatial_reverse)
        if slot in self._cache:
            self._cache.move_to_end(slot)
            return self._cache[slot], "fast"
        members = self._members.get(key, ())
        if len(members) > self._deep:
            return None, "deep"
        training, used, views = [], [], {}
        occurrences = defaultdict(list)
        inspected = 0
        for sid in sorted(members):
            pin, r = self._active[sid]
            eid = _id(r.scope, r.event)
            if eid not in views:
                inspected += self._counts[eid]
                if inspected > self._deep:
                    return None, "deep"
                views[eid] = self._atlas.event(self._owner, eid)
            ev = views[eid]
            if (
                ev.status == "observed"
                and len(ev.variants[0].groups) >= self._minimum
                and self._atlas.current(self._owner, pin)
            ):
                if spatial_reverse is not None:
                    if r.before_levels is None:
                        continue
                    occurrences[eid].append(r)
                elif dict(r.before).keys() & dict(r.after).keys():
                    training.append((pin.group, r.event, r.before, r.after))
                else:
                    continue
                used.append(sid)
        if spatial_reverse is None:
            chart = fit(training, self.codec, self._minimum)
        else:
            chart = compile_chart(
                (occurrences[eid] for eid in sorted(occurrences)),
                self._minimum,
                reverse=spatial_reverse,
            )
            if chart is None:
                return None, "deep"
        pair = chart, tuple(used)
        cost = self._size(*pair)
        if members and cost <= self._budget:
            while self._used + cost > self._budget:
                self._used -= self._size(*self._cache.popitem(last=False)[1])
            self._cache[slot] = pair
            self._used += cost
        return pair, "deep"

    def relation_space(self, *, scope, context, time, descriptors, operators, width=512, robust=False):
        """Compile HKB-03 exclusively from currently corroborated relation endpoints."""
        from .relations import RelationSpace

        return RelationSpace(self, scope=scope, context=context, time=time,
                             descriptors=descriptors, operators=operators, width=width, robust=robust)

    def spatial(self, packet, *, compact=False):
        """Compile on demand. No admission of predicted features as observations."""
        q = Query.parse(packet)
        source = Field.from_query(q)
        cue = Field.unpack(source.pack()) if compact else source
        evidence = self.read(packet)
        start = SpatialRead(evidence.status, evidence.query_sha, cue, evidence)
        if len(q.orientations) != 1:
            return replace(start, status="uncertain")
        if evidence.status not in ("unknown", "observed"):
            return start
        o = q.orientations[0]
        reverse = o.from_role == self.roles[o.predicate][1]
        levels = defaultdict(lambda: defaultdict(set))
        for sid, *_ in evidence.pins:
            _, row = self._active[sid]
            for i, v in (row.before_levels if reverse else row.after_levels) or ():
                levels[i][v].add(row.group)
        observed = []
        for i, claims in sorted(levels.items()):
            v, groups = next(iter(claims.items()))
            status = ("conflict" if len(claims) > 1 else
                      "insufficient_evidence" if len(groups) < self._minimum else "observed")
            observed.append((LABELS[i], status, v if status == "observed" else None))
        start = replace(start, observed_levels=tuple(observed))
        key = (q.scope, q.context, q.time, o.predicate)
        pair, route = self._fit(key, spatial_reverse=reverse)
        if pair is None:
            return replace(start, status="budget_exhausted", route=route)
        chart, sources = pair
        rows, skipped = chart.predict(cue)
        if compact and cue != source and rows:
            # This API still owns the original query. Do not invent a winner
            # when lattice rounding crosses a soft decision boundary.
            full = {row.facet: row.candidates for row in chart.predict(source)[0]}
            safe = tuple(row for row in rows if full.get(row.facet) == row.candidates)
            if len(safe) != len(rows):
                reasons = Counter(dict(skipped))
                reasons["lattice_boundary"] += len(rows) - len(safe)
                skipped = tuple(sorted(reasons.items()))
                rows = safe
        return replace(start, status="inferred" if rows else "unknown",
                       predictions=rows, skipped=skipped, route=route,
                       pins=tuple(_receipt(self._active[s][0]) for s in sources))

    def spatial_alternatives(self, packet):
        """Read complete alternatives before mixing their predictions."""
        from .alternatives import read_alternatives

        return read_alternatives(self, packet)

    def alternatives_current(self, packet, prior):
        from .alternatives import Mixture

        return (type(prior) is Mixture and prior.status == "inferred"
                and prior == self.spatial_alternatives(packet))

    def spatial_current(self, packet, prior, *, compact=False):
        return (type(prior) is SpatialRead and prior.status == "inferred"
                and replace(prior, route="deep") ==
                replace(self.spatial(packet, compact=compact), route="deep"))

    def predict(self, packet):
        """Contextual transfer to a held identity. No answer lookup or factual write."""
        q = Query.parse(packet)
        if len(q.orientations) != 1:
            return Prediction("uncertain", self.codec)
        o = q.orientations[0]
        issue = self._direction(q, o)
        if issue:
            return Prediction(issue, self.codec)
        key = (q.scope, q.context, q.time, o.predicate)
        pair, route = self._fit(key)
        if pair is None:
            return Prediction("budget_exhausted", self.codec)
        chart, sources = pair
        rows = chart.predict(q.micro, reverse=o.from_role == self.roles[o.predicate][1])
        pins = tuple(_receipt(self._active[s][0]) for s in sources)
        return Prediction(
            "inferred" if rows else "unknown",
            self.codec,
            rows,
            pins,
            route,
            sha256(q.wire()).hexdigest(),
        )

    def prediction_current(self, packet, prediction):
        if type(prediction) is not Prediction or prediction.status != "inferred":
            return False
        return replace(prediction, route="deep") == replace(
            self.predict(packet), route="deep"
        )

    def navigate(self, packet):
        """Transfer through a learned chart, then rank witnessed endpoint prototypes.

        Facet salience comes from the signed 64D cue magnitude. The mixture sets
        the orientation. Only current pairs, not external answer IDs, form the bank.
        """
        q = Query.parse(packet)
        actual = self.read(packet)
        if actual.status not in ("unknown", "observed", "ambiguous"):
            return Navigation(actual.status)
        guess = self.predict(packet)
        if guess.status != "inferred":
            return Navigation(guess.status)
        o = q.orientations[0]
        forward = o.from_role == self.roles[o.predicate][0]
        bank = defaultdict(list)
        for sid, *_ in guess.pins:
            _, row = self._active[sid]
            identity = row.right if forward else row.left
            target = row.after if forward else row.before
            bank[identity].append((row.group, as_micro(target)))
        prototypes = {
            i: fit_attractor(i, obs, min_groups=self._minimum).field
            for i, obs in bank.items()
        }
        predicted = field({k: list(w) for k, w, _ in guess.features})
        ranking = replace(q, micro=predicted).rank(prototypes)[:2]
        if not ranking:
            return Navigation("unknown")
        tied = (
            len(ranking) == 2
            and abs(ranking[0][1] - ranking[1][1]) <= 1e-8
            and abs(ranking[0][2] - ranking[1][2]) <= 1e-8
        )
        return Navigation("uncertain" if tied else "inferred", ranking, guess.pins)

    def interact(self, packet):
        """One deterministic handoff. Unavailable or disputed facts suppress suggestions."""
        query = Query.parse(packet).wire()
        frame = self.read(query)
        denied = frame.status not in ("unknown", "observed", "ambiguous")
        if denied:
            return Interaction(
                query,
                frame,
                Prediction(frame.status, self.codec),
                Navigation(frame.status),
            )
        prediction = self.predict(query)
        return Interaction(query, frame, prediction, self.navigate(query))

    def interaction_current(self, prior):
        if type(prior) is not Interaction:
            return False
        # A cold and a cached chart may serve the same evidence.
        current = self.interact(prior.query)
        return (
            current.evidence == prior.evidence
            and current.candidates == prior.candidates
            and (
                replace(current.prediction, route="deep")
                == replace(prior.prediction, route="deep")
            )
        )

    def dumps(self):
        """Canonical source journal, not a pickle. Derived geometry is rebuilt lazily."""
        return encode(
            {
                "version": _SCHEMA,
                "namespace": self._owner.namespace,
                "identities": sorted(self._anchors),
                "predicates": dict(self.roles),
                "parameters": [asdict(v) for _, v in sorted(self.parameters.items())],
                "codec": self.codec,
                "min_groups": self._minimum,
                "fast_limit": self._fast,
                "deep_limit": self._deep,
                "cache_bytes": self._budget,
                "actions": [
                    [op, decode(v) if op == "write" else v] for op, v in self._journal
                ],
            }
        )

    @classmethod
    def loads(cls, raw):
        obj = decode(raw, 16 << 20)
        keys(
            obj,
            "version namespace identities predicates parameters codec min_groups "
            "fast_limit deep_limit cache_bytes actions",
        )
        require(obj.pop("version") == _SCHEMA, "unsupported journal version")
        actions = obj.pop("actions")
        require(type(actions) is list and len(actions) <= 16384, "bounded actions")
        obj["parameters"] = tuple(ParameterSpec(**p) for p in obj["parameters"])
        body = cls(**obj)
        for op, data in actions:
            if op == "write":
                rev = integer(data["revision"])
                change = body.write(
                    encode(data), expected_prior=rev - 1 if rev else None
                )
                require(change.operation == "write", "duplicate replay")
            else:
                require(op == "revoke", "unknown action")
                body.revoke(tuple(data))
        require(body.dumps() == raw, "noncanonical journal")
        return body

    def snapshot(self):
        """Lossless cold journal with corruption check. No authentication claim."""
        raw = self.dumps()
        require(len(raw) <= 16 << 20, "journal too large")
        return b"HKB1" + sha256(raw).digest() + zlib.compress(raw, 6)

    @classmethod
    def restore(cls, blob):
        limit = 16 << 20
        require(
            type(blob) is bytes
            and 36 < len(blob) <= limit + 65536
            and blob[:4] == b"HKB1",
            "invalid snapshot",
        )
        stream = zlib.decompressobj()
        try:
            raw = stream.decompress(blob[36:], limit + 1)
        except zlib.error as exc:
            raise ValueError("invalid deflate payload") from exc
        require(
            stream.eof
            and not stream.unused_data
            and not stream.unconsumed_tail
            and len(raw) <= limit
            and sha256(raw).digest() == blob[4:36],
            "damaged snapshot",
        )
        return cls.loads(raw)

    def allocation(self):
        return dict(
            self._atlas.allocation(self._owner),
            postings=len(self._postings),
            posting_refs=sum(map(len, self._postings.values())),
            learned_charts=len(self._cache),
            chart_cache_bytes=self._used,
            coordinate_bytes=sum(len(c.payload) for c, _ in self._cache.values()),
            journal_bytes=len(self.dumps()),
        )
