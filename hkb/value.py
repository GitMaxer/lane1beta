"""One-step value of a measurement for selection among frozen law books."""
from dataclasses import dataclass
import numpy as np
from .core import digest
from .semantic import _readonly
from .multiscale import _fixed


@dataclass(frozen=True)
class Question:
    plan: str
    step: int
    index: int
    query: object
    gain: float


class Candidates:
    """Columns are unlabeled cases. Rows represent complete, fixed hypotheses."""
    def __init__(self, world, panel, votes, *, accuracy=.75):
        _fixed(panel)
        if panel != panel.view.extract(world, panel.queries):
            raise ValueError("unverified pool")
        if len({q.scope for q in panel.queries}) != 1:
            raise ValueError("one destination at a time")
        n, k = len(panel.queries), len(panel.view.classes)
        if not 1/k < accuracy < 1:
            raise ValueError("invalid observation channel")
        names, rows, seen = [], [], set()
        for name, row in votes.items():
            code = np.asarray(row)
            if (not name or code.shape != (n,) or code.dtype.kind not in "iu" or
                    code.min() < 0 or code.max() >= k):
                raise ValueError("invalid candidate")
            key = tuple(code.tolist())
            if key not in seen:
                seen.add(key)
                names.append(name)
                rows.append(key)
        if not rows:
            raise ValueError("no hypotheses")
        self.names, self.panel = tuple(names), panel
        self.votes = _readonly(np.asarray(rows, dtype=int))
        patterns, inverse = np.unique(self.votes.T, axis=0, return_inverse=True)
        self.group = _readonly(inverse.ravel())
        other = (1-accuracy)/(k-1)
        self.channel = _readonly(np.where(patterns[:, None, :] == np.arange(k)[None, :, None],
                                           accuracy, other))
        diff = (self.votes[:, None, :] != self.votes[None, :, :]).mean(2)
        self.loss = _readonly(1-accuracy + (accuracy-other)*diff)
        self.key = digest([world.version, vars(panel.view), [vars(q) for q in panel.queries],
                           self.names, self.votes.tolist(), accuracy])

    def utility(self, weights):
        """Expected future loss, summed over outcomes before normalizing posteriors."""
        joint = self.channel * weights
        risks = joint @ self.loss.T
        risk = float(np.min(self.loss @ weights))
        gain = risk - risks.min(axis=2).sum(axis=1)
        mass = joint.sum(2)
        entropy = -(mass*np.log(mass)).sum(1)
        return gain.clip(0).round(12), entropy.round(12)


class Research:
    """Only explicit responses can change the posterior. Full-budget comparisons."""
    policies = ("random", "entropy", "static", "value")

    def __init__(self, candidates, budget, seed, policy="value"):
        n = len(candidates.panel.queries)
        if policy not in self.policies or type(budget) is not int or not 0 <= budget <= n:
            raise ValueError("unknown policy or invalid budget")
        self.pool = candidates
        self.policy, self.budget = policy, budget
        self.key = digest([candidates.key, budget, seed, policy])
        self._weights = np.full(len(candidates.names), 1/len(candidates.names))
        self._order = np.random.default_rng(seed).permutation(n)
        self._initial = candidates.utility(self._weights)
        self._log, self._pending = [], None

    @property
    def history(self):
        return tuple(self._log)

    @property
    def posterior(self):
        return tuple(float(x) for x in self._weights)

    @property
    def winner(self):
        risk = self.pool.loss @ self._weights
        return self.pool.names[int(risk.round(12).argmin())]

    def ask(self):
        if self._pending is not None:
            return self._pending
        if len(self._log) >= self.budget:
            return None
        gain, entropy = self.pool.utility(self._weights)
        score, secondary = self._initial if self.policy == "static" else (gain, entropy)
        indices = self._order
        if self.policy != "random":
            if self.policy != "entropy":
                g = score[self.pool.group[indices]]
                indices = indices[g == g.max()]
            h = secondary[self.pool.group[indices]]
            indices = indices[h == h.max()]
        i = int(indices[0])
        self._pending = Question(self.key, len(self._log), i, self.pool.panel.queries[i],
                                 float(gain[self.pool.group[i]]))
        return self._pending

    def observe(self, world, request, label):
        if (world.version != self.pool.panel.version or request is None or
                request != self._pending or label not in request.query.candidates):
            raise ValueError("stale, invalid or unsolicited answer")
        i = request.index
        k = request.query.candidates.index(label)
        self._weights *= self.pool.channel[self.pool.group[i], k]
        self._weights /= self._weights.sum()
        self._order = self._order[self._order != i]
        self._log.append((request, label))
        self._pending = None
