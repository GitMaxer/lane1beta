"""HKB-04. Frozen, validated relation operators acting on a recovered dense state."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256

import numpy as np

from .body import _id
from .contract import LABELS, Query, decode, encode, integer, name, require
from .joint import Facts, factual
from .lattice import Field
from .readplan import ReadPlan
from .relation_learning import Pair, learn
from .relations import MAX_DEPTH, _facts
from .superposition import Memory, address, basis, TOL


def _atoms(field):
    require(
        field and all(max(w) == 1.0 and sum(w) == 1.0 for _, w in field),
        "this calibration requires witnessed vertices",
    )
    return tuple(3 * i + w.index(1.0) for i, w in field)


@dataclass(frozen=True)
class Law:
    name: str
    source: tuple
    destination: tuple
    train: int
    validation: int

    def transform(self, z, h, inverse=False):
        a, b = (
            (self.destination, self.source)
            if inverse
            else (self.source, self.destination)
        )
        # Factored orthogonal transform on the admitted subspace. This
        # applies directly to the dense state, with no intermediate decisions.
        x = h[:, a].T @ z
        if np.max(np.abs(h[:, a] @ x - z)) > 1e-10:
            return None
        return h[:, b] @ x


@dataclass(frozen=True)
class Program:
    calibration: object
    epoch: int
    location: tuple
    laws: tuple
    groups: tuple
    proof: str
    digest: str
    _binding: tuple = field(repr=False, compare=False)

    def current(self):
        try:
            owner,atlas,epoch=self._binding
            if (self.calibration._owner is not owner or self.calibration._atlas is not atlas
                    or type(self.epoch) is not int or self.epoch != epoch or atlas.epoch != epoch):
                return False
            atlas._check(owner)
            return self.digest == sha256(self.packed()).hexdigest()
        except (AttributeError,TypeError,ValueError):
            return False

    def content_current(self):
        """Digest compatibility check; current() additionally validates owner/epoch."""
        try: return sha256(self.packed()).hexdigest() == self.digest
        except (AttributeError,TypeError,ValueError): return False

    def packed(self):
        return encode(
            [
                "hkb.laws.v1",
                self.location,
                [asdict(law) for law in self.laws],
                self.groups,
                self.proof,
            ]
        )


def freeze(calibration, location, operators):
    """Fit on Atlas-qualified single events. Require an audited bijection on whole facets."""
    scope, context, time = location
    location = (name(scope), name(context), integer(time))
    require(
        type(operators) is tuple
        and 1 <= len(operators) <= 32
        and len(set(operators)) == len(operators)
        and all(name(op) in calibration.roles for op in operators),
        "declared training relations",
    )
    epoch = calibration._atlas.epoch
    facts, receipts = _facts(calibration, location, operators)
    groups = {}
    owners = {}
    rows = {op: {"fit": [], "validate": []} for op in operators}
    for r, gs in facts:
        entries = calibration._members_of(
            calibration._atlas.event(calibration._owner, _id(r.scope, r.event))
        )
        require(
            r.partition in ("fit", "validate")
            and all((v.before, v.after) == (r.before, r.after) for _, v in entries),
            "disputed calibration",
        )
        for group in gs:
            require(
                groups.setdefault(group, r.partition) == r.partition, "group overlap"
            )
        for subject in (r.left, r.right):
            require(
                owners.setdefault(subject, r.partition) == r.partition, "entity overlap"
            )
        rows[r.predicate][r.partition].append(
            Pair(_atoms(r.before), _atoms(r.after), gs)
        )
    laws = []
    for op, parts in sorted(rows.items()):
        fit = learn(192, parts["fit"], parts["validate"])
        require(fit.kernel is not None, fit.status)
        table = fit.kernel.dense()
        src = np.flatnonzero(fit.kernel.covered())
        dst = table[src].argmax(axis=1)
        require(
            len(src) > 0
            and np.all(table[src, dst] == 1.0)
            and np.all(np.count_nonzero(table[src], axis=1) == 1)
            and len(set(dst)) == len(dst),
            "noninvertible law",
        )
        # A facet can move across HMCE categories, but all three poles must
        # travel together. No feature or orientation is supplied at inference.
        require(
            len(src) % 3 == 0
            and np.all(src.reshape(-1, 3) % 3 == np.arange(3))
            and all(len(set(row // 3)) == 1 for row in dst.reshape(-1, 3)),
            "incomplete or split triad",
        )
        laws.append(
            Law(
                op,
                tuple(map(int, src)),
                tuple(map(int, dst)),
                fit.train,
                fit.validation,
            )
        )
    proof = sha256(encode([calibration._owner.namespace, receipts])).hexdigest()
    result=Program(calibration,epoch,location,tuple(laws),tuple(sorted(groups)),proof,"",
                   (calibration._owner,calibration._atlas,epoch))
    result=replace(result,digest=sha256(result.packed()).hexdigest())
    require(result.current(),"concurrent calibration change")
    return result


def signal(field, width):
    h = basis(width)
    return sum(h[:, 3 * i : 3 * i + 3] @ p for i, _, p in field.rows)


def condition(field, query):
    """Condition the inferred start only. A missing cue never creates evidence.

    Optional single-interpretation v2 likelihoods, with neutral gain at zero
    salience. A queried ordinal must match the witnessed state. An incompatible
    likelihood at unit gain abstains. No independence across parse branches.
    """
    observed = {i: (level, p) for i, level, p in field.rows}
    if any(i not in observed or observed[i][0] != level for i, level in query.levels):
        return None
    hints = dict(query.micro)
    result = []
    for i, level, p in field.rows:
        if i in hints:
            gain = abs(query.cue64[i])
            w = np.asarray(p) * (1.0 - gain + 3.0 * gain * np.asarray(hints[i]))
            if w.sum() < 1e-10:
                return None
            p = tuple(map(float, w / w.sum()))
        result.append((i, level, p))
    return Field(tuple(result))


def components(z):
    """Decode only for reporting. The next step always consumes z."""
    scores = (basis(len(z))[:, :192].T @ z).reshape(64, 3)
    result = []
    for i, p in enumerate(scores):
        if max(abs(p)) < 1e-10:
            continue
        require(min(p) >= -1e-8 and abs(p.sum() - 1.0) < 1e-8, "trajectory off simplex")
        p = np.maximum(p, 0.0)
        result.append((LABELS[i], tuple(map(float, p / p.sum()))))
    return tuple(result)


@dataclass(frozen=True)
class Trajectory:
    status: str
    query: Query
    facts: Facts
    memory: str
    theta: str
    path: tuple
    inverse: bool
    recovered: Field | None = None
    inferred: tuple = ()
    failed_step: int | None = None
    inferred_levels: tuple = ()  # witnessed destination layout, not a learned numeric label
    execution_permitted: bool = field(default=False, init=False)

    def __post_init__(self):
        if self.inferred_levels:
            require(type(self.inferred_levels) is tuple and self.status=="inferred"
                    and all(type(row) is tuple and len(row)==2 and row[0] in LABELS
                            and type(row[1]) is int and 0<=row[1]<64 for row in self.inferred_levels)
                    and tuple(k for k,_ in self.inferred_levels)==tuple(k for k,_ in self.inferred),
                    "inferred ordinal layout must match inferred facets")

    @property
    def inferred_mask(self):
        return sum(1 << LABELS.index(k) for k, _ in self.inferred)

    def wire(self):
        data = asdict(self)
        data["execution_permitted"] = False
        if not self.inferred_levels:
            data.pop("inferred_levels",None)  # preserve legacy HKB-04 wire
        for k, v in vars(self.facts).items():
            if k.endswith("_mask"):
                data["facts"][k] = hex(v)
        data["facts"]["unknown_micro_mask"] = hex(self.facts.unknown_mask)
        data["query"] = decode(self.query.wire())
        data["version"] = "hkb.trajectory.v1"
        data["inferred_mask"] = hex(self.inferred_mask)
        return encode(data)


def _recover_start(memory, location, groups, q, facts, plan=None):
    """Common witness and interference checks for both kinds of transition."""
    if facts.evidence.status != "observed":
        return facts.evidence.status, None, None
    if address(q)[:3] != location:
        return "wrong_context", None, None
    if set(facts.evidence.groups).intersection(groups):
        return "group_overlap", None, None
    if facts.conflict_mask or facts.insufficient_mask:
        return "disputed_field", None, None
    if facts.micro_mask != facts.paired.mask or not facts.paired.rows:
        return "incomplete_field", None, None
    require(plan is None or type(plan) is ReadPlan, "layout-only plan")
    status, field = (
        memory.recover(address(q)) if plan is None else plan.recover(memory, address(q))
    )
    if field is None:
        return status, None, None
    # The distributed state is the computational input; the separate witness
    # lane verifies that its recovered content actually belongs to this epoch.
    # No substitution of expected values, including as a fallback.
    expected,received=facts.paired.rows,field.rows
    if len(received)!=len(expected) or any(
        observed[:2]!=recovered[:2] or
        not np.allclose(observed[2],recovered[2],rtol=0.0,atol=TOL)
        for observed,recovered in zip(expected,received,strict=True)):
        return "interference", None, None
    start = condition(field, q)
    if start is None:
        return "incompatible_cue", None, None
    return "recovered", field, start


def travel(memory, program, packet, path, *, inverse=False, plan=None):
    """Addressed, exact factual lane plus a trajectory derived exclusively from M."""
    require(
        type(memory) is Memory and type(program) is Program, "typed memory and program"
    )
    require(
        type(path) is tuple
        and 1 <= len(path) <= MAX_DEPTH
        and all(name(p) for p in path)
        and type(inverse) is bool,
        "ordered relation program",
    )
    q = Query.parse(packet)
    require(q.levels is not None and len(q.orientations) == 1, "one v2 orientation")
    facts = factual(memory.owner, q)

    def finish(status, **kwargs):
        return Trajectory(
            status, q, facts, memory.generation, program.digest, path, inverse, **kwargs
        )

    if not memory.current() or not program.current():
        return finish("stale")
    status, field, start = _recover_start(memory, program.location, program.groups, q, facts, plan)
    if start is None:
        return finish(status)
    z = signal(start, memory.width)
    laws = {law.name: law for law in program.laws}
    for step, op in enumerate(reversed(path) if inverse else path, 1):
        if op not in laws:
            return finish("unknown_relation", failed_step=step)
        z = laws[op].transform(z, basis(memory.width), inverse)
        if z is None:
            return finish("unsupported", failed_step=step)
    return finish("inferred", recovered=field, inferred=components(z))


def trajectory_current(memory, program, prior, *, plan=None):
    if (
        type(prior) is not Trajectory
        or prior.status != "inferred"
        or not memory.current()
        or not program.current()
    ):
        return False
    return prior == travel(
        memory,
        program,
        prior.query.wire(),
        prior.path,
        inverse=prior.inverse,
        plan=plan,
    )
