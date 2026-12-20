"""Bounded toy chemistry. These are engineering variables, not biological concentrations."""
from dataclasses import dataclass
import copy
import numpy as np


@dataclass(frozen=True)
class Actuation:
    tick: int
    release: np.ndarray
    excitation: np.ndarray
    inhibition: np.ndarray
    coincidence: np.ndarray
    threshold: np.ndarray


class Chemistry:
    def __init__(self, zones):
        self.zones = zones
        self.tick = 0
        self.atp = np.ones(zones)
        self.ado = np.zeros(zones)
        self.ach = 0.5
        # Fixed heterogeneous receptor profiles (not trained in v0.1).
        self.receptor = np.linspace(0.8, 1.2, zones)

    def actuation(self):
        release = self.atp / (1 + (self.ado / 0.35)**2)
        a = Actuation(self.tick, release, np.ones(self.zones), 1 + self.ado,
                      1 + self.receptor * (self.ach - 0.5), 1 + 0.25 * self.ado)
        for v in vars(a).values():
            if isinstance(v, np.ndarray): v.setflags(write=False)
        return a

    def observe(self, input_rate, output_rate):
        a, b = np.asarray(input_rate, float), np.asarray(output_rate, float)
        if a.shape != (self.zones,) or b.shape != a.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)) or np.any((a<0)|(a>1)|(b<0)|(b>1)):
            raise ValueError('expected bounded zonal rates')
        load = 0.5 * (a + b)
        self.atp = np.clip(self.atp + 0.025*(1-self.atp) - 0.04*load, 0, 1)
        self.ado = np.clip(0.98*self.ado + 0.035*load, 0, 1)
        # ACh remains externally configurable in v0.1; no pretend learned policy.
        self.tick += 1

    def snapshot(self):
        return copy.deepcopy(vars(self))

    def restore(self, state):
        self.__dict__.update(copy.deepcopy(state))
