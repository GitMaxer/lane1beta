"""Plan one intervention at a time, then challenge the frozen proposal on fresh objects."""

from dataclasses import dataclass

import numpy as np

from ..discovery import frozen
from .model import TOLERANCE, Candidate, Chart, Search
from .observations import CONDITIONS, Receipt, Request, vector


@dataclass(frozen=True, eq=False)
class Verdict:
    status: str
    proposal: Candidate | None
    reviewed: int
    collisions: int
    retries: int = 0

    @property
    def execution_permitted(self):
        return False

    def predict(self, state, condition, *, inverse=False):
        if self.status != "verified" or self.proposal is None:
            return None
        if condition not in CONDITIONS:
            raise ValueError("unknown context")
        law = self.proposal.law(condition)
        x = vector(state)
        z = law.chart.encode(x)
        if np.linalg.norm(law.chart.decode(z) - x) > 0.12:
            return None
        if inverse:
            if law.rank < law.chart.dim:
                return None
            return frozen(law.chart.decode(np.linalg.solve(law.matrix.T, z - law.bias)))
        return frozen(law.apply(x))


class Explorer:
    """Policy has access to candidate 64D inputs and receipts, never the evaluator."""

    def __init__(
        self,
        states,
        ports,
        *,
        seed=0,
        policy="active",
        split=True,
        orthogonal=False,
        mode="paired",
    ):
        if (
            policy not in ("active", "passive", "random", "coverage", "hybrid")
            or type(ports) is not int
            or not 1 <= ports <= 64
        ):
            raise ValueError("unknown policy or action count")
        if mode not in ("paired", "copies", "treated"):
            raise ValueError("invalid sensor treatment")
        self.pool = frozen(np.stack([vector(x) for x in states]))
        self.chart = Chart.learn(self.pool)
        self.grid = np.column_stack(
            [self.chart.encode(self.pool), np.ones(len(self.pool))]
        )
        self.ports = ports
        self.policy = policy
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.options = {"split": split, "orthogonal": orthogonal}
        self.rows = [[] for _ in range(ports)]
        self.models = [Search(self.chart, (), **self.options) for _ in self.rows]
        self.counts = np.zeros(ports, int)
        self.pending = None
        self.groups = set()
        self.log = []

    def ask(self):
        if self.pending is not None:
            raise ValueError("pending request needs its own outcome")
        candidates = np.arange(self.ports)
        adaptive = self.policy in ("active", "hybrid")
        if adaptive:
            candidates = [
                i for i, m in enumerate(self.models) if m.status == "exploring"
            ]
            if not candidates:
                return None
        if self.policy == "hybrid":
            i = int(min(candidates, key=lambda k: (len(self.rows[k]), self.counts[k])))
        else:
            i = int(min(candidates, key=lambda k: self.counts[k]))
        reason = self.policy
        warm = self.policy == "hybrid" and len(self.rows[i]) < self.chart.dim + 3
        if adaptive and not warm:
            scores, reason = self.models[i].next(self.grid)
            if isinstance(scores, Request):
                self.pending = (scores, reason)
                return scores
            # Random tie breaking prevents an arbitrary basis order from deciding.
            c, j = np.unravel_index(
                (scores + self.rng.random(scores.shape) * 1e-10).argmax(), scores.shape
            )
        elif self.policy == "coverage" or warm:
            used = [np.r_[self.chart.encode(q.state), 1.0] for q, _ in self.rows[i]]
            seen = np.asarray(used).reshape(-1, self.grid.shape[1])
            inv = np.linalg.inv(seen.T @ seen + 0.02 * np.eye(self.grid.shape[1]))
            j = int(((self.grid @ inv) * self.grid).sum(1).argmax())
            position = len(used) if warm else int(self.counts[i])
            c = (position * 3 + i) % len(CONDITIONS)
            reason = "coverage"
        else:
            c = int(self.rng.integers(len(CONDITIONS)))
            j = int(self.rng.integers(len(self.pool)))
            # The replay log favors common settings, even with balanced port counts.
            if self.policy == "passive" and self.rng.random() < 0.8:
                c = 0
        q = Request(i, self.pool[j], CONDITIONS[c])
        self.pending = (q, reason)
        return q

    def observe(self, receipt):
        """Ingest an externally selected intervention without faking a policy choice."""
        if self.pending is not None or not isinstance(receipt, Receipt):
            raise ValueError("unexpected external observation")
        q = receipt.request
        if (
            q.port >= self.ports
            or not np.any(np.all(self.pool == q.state, axis=1))
            or receipt.group in self.groups
        ):
            raise ValueError("foreign observation or repeated specimen")
        self.pending = (q, "external")
        self.tell(receipt)

    def tell(self, receipt):
        if self.pending is None or type(receipt) is not Receipt:
            raise ValueError("unexpected evidence")
        q, reason = self.pending
        if receipt.group in self.groups or receipt.request.key != q.key:
            raise ValueError("repeated specimen or mismatched intervention")
        value, discord = receipt.estimate(mode=self.mode)
        i = q.port
        if value is not None:
            self.rows[i].append((q, value))
            self.models[i] = Search(self.chart, tuple(self.rows[i]), **self.options)
        self.counts[i] += 1
        self.groups.add(receipt.group)
        self.log.append(
            (receipt, reason, discord, value is None, self.models[i].status)
        )
        self.pending = None

    def run(self, sample, limit):
        if type(limit) is not int or limit < 0:
            raise ValueError("a nonnegative trial budget is required")
        while len(self.log) < limit:
            q = self.ask()
            if q is None:
                break
            self.tell(sample(q, f"fit-{len(self.log)}"))
        return self


def review(explorer, states, sample, *, reserve=0):
    """Fixed eight contexts plus two actively chosen pairs per action.

    No feedback to the learner. Every review input is disjoint from the
    acquisition pool. Repeats between actions require separate specimens.
    """
    if type(reserve) is not int or reserve < 0:
        raise ValueError("invalid review allowance")
    if explorer.pending is not None:
        raise ValueError("finish the current experiment before review")
    states = np.stack([vector(s) for s in states])
    seen = {x.tobytes() for x in explorer.pool}
    keys = {x.tobytes() for x in states}
    if len(states) < 16 or len(keys) != len(states) or seen & keys:
        raise ValueError("fresh review states required")
    groups = set(explorer.groups)
    verdicts = []
    for port, search in enumerate(explorer.models):
        plan = [
            Request(port, x, c) for x, c in zip(states[:8], CONDITIONS, strict=True)
        ]
        model = search.candidate
        available = states[8:]
        for condition in (CONDITIONS[0], CONDITIONS[-1]):
            pair = model.law(condition).collision_pair(available) if model else None
            ids = list(pair or (0, 1))
            plan.extend(Request(port, available[j], condition) for j in ids)
            available = np.delete(available, ids, axis=0)
        observed = []
        retries = 0
        for k, q in enumerate(plan):
            group = f"review-{port}-{k}"
            for attempt in range(3):
                if attempt:
                    reserve -= 1
                    retries += 1
                r = sample(
                    q, group if not attempt else f"{group}-retry-{attempt}", audit=True
                )
                if (
                    type(r) is not Receipt
                    or r.group in groups
                    or r.request.key != q.key
                ):
                    raise ValueError("review leakage or mismatched intervention")
                groups.add(r.group)
                value = r.estimate()[0]
                if value is not None or not reserve or model is None:
                    break
            observed.append(value)
        n = sum(y is not None for y in observed)
        status, collisions = verify(model, plan, observed)
        verdicts.append(
            Verdict(
                search.status if model is None else status,
                model,
                n,
                collisions,
                retries,
            )
        )
    return tuple(verdicts)


def verify(model, plan, observed):
    if model is None:
        return "absent", 0
    counted = [0] * len(model.laws)
    witnessed = set()
    errors = []
    for k, (q, y) in enumerate(zip(plan, observed, strict=True)):
        if y is None:
            continue
        law = model.law(q.condition)
        branch = model.laws.index(law)
        if k < 8:
            counted[branch] += 1
        errors.append(np.linalg.norm(law.apply(q.state) - y))
        if k in (9, 11) and observed[k - 1] is not None:
            span = np.linalg.norm(q.state - plan[k - 1].state)
            if span > 0.6 and np.linalg.norm(y - observed[k - 1]) < 0.075:
                witnessed.add(branch)
    needed = {i for i, m in enumerate(model.laws) if m.rank < m.chart.dim}
    if min(counted) < (6 if len(counted) == 1 else 3):
        return "insufficient_review", len(witnessed)
    if max(errors) > TOLERANCE:
        return "failed_prediction", len(witnessed)
    if needed != witnessed:
        return "loss_unconfirmed", len(witnessed)
    return "verified", len(witnessed)
