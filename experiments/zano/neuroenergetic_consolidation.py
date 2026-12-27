"""Wave 40c: bounded, selected-only consolidation of economic evidence.

An isolated controller, not an owner of neural state. Always is the measured
safe default from Wave39b. A prior may only nominate a finite local probe;
all four actions still pass the original exact native replay contract.
"""
from collections import deque
from dataclasses import asdict, dataclass, field
import math
import time
import json

from neuroenergetic_arbitration import Config, Context, Decision, MODES
from neuroenergetic_meta_memory import (Domain, MAX_BYTES, _canonical, _digest,
                                        _keys, _int, _unique_pairs)

SCHEMA = 1
ARMS = ("periodic", "reserved", "full")
BASELINE = "always"


@dataclass(frozen=True)
class ConsolidationPolicy:
    min_visits: int = 4
    min_horizon_bin: int = 5
    lease_visits: int = 12
    max_sessions_age: int = 8
    ttl_seconds: int = 3600
    max_records: int = 96
    max_validations: int = 24
    per_context_validations: int = 6
    margin: float = .05
    overhead_ns: int = 20_000

    def __post_init__(self):
        for v, lo, hi in (
            (self.min_visits, 2, 128), (self.min_horizon_bin, 0, 9),
            (self.lease_visits, 1, 128), (self.max_sessions_age, 1, 128),
            (self.ttl_seconds, 1, 86400), (self.max_records, 1, 512),
            (self.max_validations, 0, 4096), (self.per_context_validations, 0, 128),
            (self.overhead_ns, 0, 10**9),
        ):
            _int(v, lo, hi)
        if type(self.margin) not in (int, float) or not math.isfinite(self.margin) or not 0 < self.margin < .5:
            raise ValueError("consolidation margin")


@dataclass(frozen=True)
class Evidence:
    context: Context
    graph: str
    mode: str
    ratio: float
    positive: bool
    session: int
    at_ns: int


def _graph(value):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("graph digest")
    return value


def _geometry(ctx):
    return ctx.width, ctx.zones, ctx.fanout, ctx.horizon_bin


def _ctx_key(ctx):
    return tuple(asdict(ctx).values())


def _now(value):
    return _int(time.time_ns() if value is None else value, 1, 2**63-1)


class ConsolidationBook:
    """One trusted lineage; one active session; bounded graph-level votes.

    No pooling of per-tick observations as independent graph observations.
    A negative exact vote is an inhibitory trace until it ages out.
    Expiration forgets evidence, NEVER replenishes either spending ledger.
    """
    def __init__(self, domain, config=Config(), policy=ConsolidationPolicy()):
        if type(domain) is not Domain or type(config) is not Config or type(policy) is not ConsolidationPolicy:
            raise ValueError("consolidation contract")
        self.domain, self.config, self.policy = domain, config, policy
        self.records = {}
        self.ledger = {}
        self.session = 0
        self.last_ns = 0
        self.parent = None
        self.active = None

    @property
    def exploration(self):
        return sum(d[0] for d in self.ledger.values())

    @property
    def validations(self):
        return sum(d[1] for d in self.ledger.values())

    def _prune(self, now):
        p = self.policy
        self.records = {k: v for k, v in self.records.items()
                        if self.session-v.session <= p.max_sessions_age
                        and now-v.at_ns <= p.ttl_seconds*10**9}

    def start(self, graph, *, now_ns=None):
        graph, now = _graph(graph), _now(now_ns)
        if self.active is not None or now < self.last_ns or self.session >= 10**9:
            raise ValueError("overlapping or invalid session")
        self.session += 1
        self.last_ns = now
        self._prune(now)
        self.active = Consolidator(self, graph, now)
        return self.active

    def _nominate(self, context, graph, tried):
        # Exact receipts nominate a probe even on a previously seen graph.
        # Cross-context votes must come from independent other graph IDs.
        exact = [e for e in self.records.values() if e.context == context]
        ranked = []
        for mode in ARMS:
            if mode in tried:
                continue
            votes = [e for e in exact if e.mode == mode]
            if any(not e.positive for e in votes):
                continue
            if votes:
                ranked.append((0, max(e.ratio for e in votes), mode, "exact"))
                continue
            broad = [e for e in self.records.values()
                     if e.mode == mode and _geometry(e.context) == _geometry(context)
                     and e.graph != graph]
            if (broad and all(e.positive for e in broad)
                    and len({e.graph for e in broad}) >= 2
                    and len({e.context for e in broad}) >= 2):
                ranked.append((1, max(e.ratio for e in broad), mode, "hierarchy"))
        if ranked:
            _, _, mode, kind = min(ranked)
            return mode, kind
        for mode in ARMS:
            if mode not in tried and not any(e.mode == mode and not e.positive for e in exact):
                return mode, "discovery"
        return None, None

    def _record(self, evidence):
        self.records[evidence.context, evidence.mode, evidence.graph] = evidence
        if len(self.records) > self.policy.max_records:
            # Deterministic oldest-first eviction; do not renew age on export.
            k = min(self.records, key=lambda x: (self.records[x].session,
                    self.records[x].at_ns, _ctx_key(x[0]), x[1], x[2]))
            del self.records[k]

    def dump(self):
        if self.active is not None or not self.session:
            raise ValueError("finished session required")
        p = dict(domain=asdict(self.domain), config=asdict(self.config), policy=asdict(self.policy),
                 session=self.session, last_ns=self.last_ns, parent=self.parent,
                 exploration=self.exploration, validations=self.validations,
                 ledger=[dict(context=asdict(c), discovery=v[0], validation=v[1])
                         for c, v in sorted(self.ledger.items(), key=lambda x: _ctx_key(x[0]))],
                 records=[asdict(v) for _, v in sorted(self.records.items(),
                          key=lambda x: (_ctx_key(x[0][0]), x[0][1], x[0][2]))])
        data = _canonical(dict(schema=SCHEMA, payload=p, sha256=_digest(p)))
        if len(data) > MAX_BYTES:
            raise ValueError("consolidation size limit")
        return data


@dataclass
class _Local:
    visits: int = 0
    anchors: deque = field(default_factory=lambda: deque(maxlen=2))
    tried: set = field(default_factory=set)
    candidate: str | None = None
    kind: str | None = None
    rates: list = field(default_factory=list)
    anchor: float = 0.
    started_at: int = 0
    lease: int = 0
    validated_rate: float = 0.


class Consolidator:
    """Two distinct current baseline measurements, two actual candidate probes.

    Empirical robust gate (worst candidate vs best baseline), not a confidence
    interval. No prior can select a lease without its own target measurements.
    Candidate cost and baseline are adjacent same-context observations, not
    counterfactual timings of an identical neural state.
    """
    def __init__(self, book, graph, now):
        self.book, self.graph, self.now = book, graph, now
        self.config = book.config
        self.serial = 0
        self.pending = None
        self.locals = {}
        self.history = []
        self.events = []
        self.drift_resets = 0

    @property
    def exploration(self):
        return self.book.exploration

    @property
    def validations(self):
        return self.book.validations

    def _budget(self, context, kind, needed):
        b, c, p = self.book, self.config, self.book.policy
        d, v = b.ledger[context]
        if kind == "discovery":
            return d+needed <= c.per_context_exploration and b.exploration+needed <= c.global_exploration
        return v+needed <= p.per_context_validations and b.validations+needed <= p.max_validations

    def _reset(self, cell):
        cell.candidate = None
        cell.kind = None
        cell.lease = 0
        cell.rates.clear()
        cell.anchors.clear()

    def choose(self, context, ticks):
        if (self.book.active is not self or self.pending is not None
                or type(context) is not Context or type(ticks) is not int or not 1 <= ticks <= 512
                or (ticks-1).bit_length() != context.horizon_bin
                or self.serial >= self.config.max_decisions):
            raise ValueError("consolidation decision")
        b, p = self.book, self.book.policy
        mode, reason, explore = BASELINE, "consolidation_baseline", False
        if context not in b.ledger and len(b.ledger) < self.config.max_contexts:
            b.ledger[context] = [0, 0]
        if context in b.ledger:
            cell = self.locals.setdefault(context, _Local())
            cell.visits += 1
            if cell.candidate is not None and self.serial-cell.started_at > self.config.max_age:
                self._reset(cell)
            while cell.anchors and self.serial-cell.anchors[0][0] > self.config.max_age:
                cell.anchors.popleft()
            if cell.lease:
                mode, reason = cell.candidate, "consolidation_lease"
            else:
                if (cell.candidate is None and cell.visits >= p.min_visits
                        and context.horizon_bin >= p.min_horizon_bin and len(cell.anchors) == 2):
                    # A blocked nomination must not prevent another eligible
                    # discovery/validation: try the next (finite) nomination.
                    blocked = set(cell.tried)
                    while True:
                        candidate, kind = b._nominate(context, self.graph, blocked)
                        if candidate is None:
                            break
                        if self._budget(context, kind, 2):
                            cell.candidate, cell.kind = candidate, kind
                            cell.tried.add(candidate)
                            cell.anchor = min(v for _, v in cell.anchors)
                            cell.started_at = cell.anchors[0][0]
                            break
                        blocked.add(candidate)
                if cell.candidate is not None:
                    if not self._budget(context, cell.kind, 1):
                        self._reset(cell)
                    else:
                        mode, reason = cell.candidate, "consolidation_probe_"+cell.kind
                        explore = cell.kind == "discovery"
                        b.ledger[context][0 if explore else 1] += 1
        d = Decision(self.serial, context, ticks, mode, reason, explore, ())
        self.pending = d
        return d

    def observe(self, decision, elapsed_ns):
        if (self.book.active is not self or self.pending is None or decision is not self.pending
                or type(elapsed_ns) is not int or not 0 < elapsed_ns <= 10**15):
            raise ValueError("consolidation measurement")
        rate = elapsed_ns/decision.ticks
        cell = self.locals.get(decision.context)
        p = self.book.policy
        drift = False

        def receipt(ratio, positive, reason):
            self.book._record(Evidence(decision.context, self.graph, decision.mode,
                                      ratio, positive, self.book.session, self.now))
            self.events.append(dict(serial=self.serial, context=asdict(decision.context),
                                    mode=decision.mode, ratio=ratio, reason=reason))

        if cell is not None:
            if decision.mode == BASELINE:
                cell.anchors.append((self.serial, rate))
            elif decision.reason.startswith("consolidation_probe_"):
                cell.rates.append((rate, decision.ticks))
                if len(cell.rates) == 2:
                    worst = max(v for v, _ in cell.rates)
                    ratio = worst/cell.anchor
                    # Both probes already execute required epochs. Charge
                    # measured positive excess vs a conservative anchor and
                    # an explicit assumed controller overhead reserve; do not
                    # claim counterfactual or guaranteed amortization.
                    loss = sum(max(0., v-cell.anchor)*ticks for v, ticks in cell.rates)
                    # Even at the shortest epoch in this horizon bin.
                    shortest = 1 if decision.context.horizon_bin == 0 else 1 + (1 << (decision.context.horizon_bin-1))
                    saving = (cell.anchor-worst)*shortest*p.lease_visits
                    accepted = ratio < 1-p.margin and saving > loss+p.overhead_ns*(p.lease_visits+2)
                    receipt(ratio, accepted, "lease_admitted" if accepted else "probe_rejected")
                    if accepted:
                        cell.lease = p.lease_visits
                        cell.validated_rate = worst
                        cell.started_at = self.serial
                    else:
                        self._reset(cell)
            elif decision.reason == "consolidation_lease":
                if rate > cell.validated_rate*self.config.drift_ratio or rate >= cell.anchor*(1-p.margin):
                    receipt(rate/cell.anchor, False, "lease_drift")
                    self.drift_resets += 1
                    drift = True
                    self._reset(cell)
                else:
                    cell.lease -= 1
                    if not cell.lease:
                        self._reset(cell)
        self.history.append(dict(serial=self.serial, mode=decision.mode, reason=decision.reason,
                                 ns_per_tick=rate, exploratory=decision.exploratory,
                                 drift_reset=drift))
        self.pending = None
        self.serial += 1
        return drift

    def finish(self):
        if self.book.active is not self or self.pending is not None:
            raise ValueError("unfinished consolidation measurement")
        # Incomplete pairs spend their actual probe tokens but cannot vote.
        self.book.active = None


def load_book(data, domain, config=Config(), policy=ConsolidationPolicy(), *, now_ns=None):
    """Atomic validation. Same-policy expiry retains both cumulative ledgers."""
    cold = ConsolidationBook(domain, config, policy)
    now = _now(now_ns)
    try:
        if type(data) is not bytes or not 0 < len(data) <= MAX_BYTES:
            return cold, "size_or_type"
        env = json.loads(data, object_pairs_hook=_unique_pairs)
        _keys(env, ("schema", "payload", "sha256"))
        if type(env["schema"]) is not int or env["schema"] != SCHEMA:
            return cold, "schema_version"
        p = env["payload"]
        if env["sha256"] != _digest(p):
            return cold, "checksum_mismatch"
        _keys(p, ("domain", "config", "policy", "session", "last_ns", "parent",
                  "exploration", "validations", "ledger", "records"))
        if Domain(**p["domain"]) != domain:
            return cold, "domain_mismatch"
        if Config(**p["config"]) != config or ConsolidationPolicy(**p["policy"]) != policy:
            return cold, "policy_mismatch"
        # Require full serialized policy even when omitted fields have defaults.
        _keys(p["config"], asdict(config))
        _keys(p["policy"], asdict(policy))
        b = ConsolidationBook(domain, config, policy)
        b.session = _int(p["session"], 1, 10**9)
        b.last_ns = _int(p["last_ns"], 1, now)
        if p["parent"] is not None:
            _graph(p["parent"])
        b.parent = env["sha256"]
        if type(p["ledger"]) is not list or len(p["ledger"]) > config.max_contexts:
            raise ValueError("ledger cap")
        for row in p["ledger"]:
            _keys(row, ("context", "discovery", "validation"))
            ctx = Context(**row["context"])
            if ctx in b.ledger:
                raise ValueError("duplicate ledger context")
            b.ledger[ctx] = [_int(row["discovery"], 0, config.per_context_exploration),
                             _int(row["validation"], 0, policy.per_context_validations)]
        if (b.exploration != _int(p["exploration"], 0, config.global_exploration)
                or b.validations != _int(p["validations"], 0, policy.max_validations)):
            raise ValueError("ledger totals")
        if type(p["records"]) is not list or len(p["records"]) > policy.max_records:
            raise ValueError("record cap")
        for row in p["records"]:
            _keys(row, ("context", "graph", "mode", "ratio", "positive", "session", "at_ns"))
            ctx, graph = Context(**row["context"]), _graph(row["graph"])
            mode, ratio, positive = row["mode"], row["ratio"], row["positive"]
            key = ctx, mode, graph
            if (ctx not in b.ledger or mode not in ARMS or key in b.records
                    or type(ratio) not in (int, float) or not math.isfinite(ratio) or not 0 < ratio <= 1e20
                    or type(positive) is not bool or (positive and ratio >= 1-policy.margin)):
                raise ValueError("evidence data")
            b.records[key] = Evidence(ctx, graph, mode, ratio, positive,
                                      _int(row["session"], 1, b.session), _int(row["at_ns"], 1, b.last_ns))
        if any(2*sum(e.context == ctx for e in b.records.values()) > sum(ledger)
               for ctx, ledger in b.ledger.items()):
            raise ValueError("unfunded evidence")
        b._prune(now)
        return b, "loaded" if b.records else "no_fresh_evidence"
    except (ValueError, KeyError, TypeError, UnicodeError, OverflowError, RecursionError):
        return cold, "invalid_memory"
