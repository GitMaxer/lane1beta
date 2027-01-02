"""A coefficient and a new cross-term after the original grammar fails."""
import numpy as np
from .frontier import Extended, evaluate, report
from .study import save, NOISE

CASES = ("11", "21", "12", "22", "plain", "other")
STRATEGIES = ("closed", "expand", "generate")


class Coupled(Extended):
    def __init__(self, seed, case):
        super().__init__(seed, "sum" if seed % 2 else "maximum", NOISE)
        self.case = case
        self.gain = np.random.default_rng([seed, 141]).uniform(.28, .62)*(-1)**seed

    def _signal(self, rows, stage):
        baseline = super()._signal(rows, stage)
        x, y = np.array(rows).T
        if self.case == "plain":
            return baseline
        if self.case == "other":
            return baseline + np.sin(.71*x*y)
        u, v = self._wave(x)-self._wave(0), self._wave(y)-self._wave(0)
        i, j = map(int, self.case)
        return baseline+self.gain*u**i*v**j


def run():
    rows = [dict(seed=seed, case=case, runs=evaluate(Coupled(seed, case), STRATEGIES, expansion=True))
            for seed in range(16400, 16412) for case in CASES]
    return report(rows, STRATEGIES, CASES)


if __name__ == "__main__":
    save("expansion", run())
