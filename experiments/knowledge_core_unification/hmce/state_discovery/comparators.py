"""Prediction baselines with access to the exact same inferred effect bank."""

from collections import Counter, defaultdict

import numpy as np


def singleton(mask):
    return mask.bit_length() - 1 if mask.bit_count() == 1 else None


class Recent:
    """Get the last known effect, command suffix and first-order Markov forecasts.

    These baselines even get the review labels for fitting. Freeze parameters
    before test time. No fit or inference has access to the simulator.
    """

    def __init__(self, trace, controls, size):
        self.last = 0
        self.table = defaultdict(Counter)
        self.counts = np.full((controls, size, size), 0.1)
        self.count = Counter()
        previous = None
        for actions, mask in trace:
            output = singleton(mask)
            if output is not None:
                self.count[output] += 1
                for n in range(min(len(actions), 3) + 1):
                    self.table[self.last, actions[len(actions) - n :]][output] += 1
                if len(actions) == 1 and previous is not None:
                    self.counts[actions[0], previous, output] += 1
                self.last = output
            previous = output
        self.transition = self.counts / self.counts.sum(axis=-1, keepdims=True)
        self.belief = np.eye(size)[self.last]

    def predict(self, actions):
        suffix = self.count.most_common(1)[0][0] if self.count else self.last
        for n in range(min(len(actions), 3), -1, -1):
            counts = self.table.get((self.last, actions[len(actions) - n :]))
            if counts and counts.total() >= 2:
                suffix = counts.most_common(1)[0][0]
                break
        for a in actions:
            self.belief = self.belief @ self.transition[a]
        return {
            "last": self.last,
            "suffix": suffix,
            "markov": int(self.belief.argmax()),
        }

    def observe(self, mask):
        output = singleton(mask)
        if output is not None:
            self.last = output
            self.belief.fill(0)
            self.belief[output] = 1
