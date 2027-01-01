"""Withhold a second wording family, keeping the Y398 seed cohort and fit schedule."""
from ..y395 import native
from ..y398.run import SEEDS

if __name__ == '__main__':
    native.SEEDS = SEEDS
    native.HELD = tuple(reversed(native.HELD))
    native.main()
