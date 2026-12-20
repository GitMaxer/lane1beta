"""SCCO-Lab 0.1: deterministic, discrete-time event compiler and chemistry.

This is an isolated experimental model, not a Ziwago checkpoint migration.
One step = 1 ms. Recurrence has strictly positive delay (one tick).
"""
from dataclasses import dataclass
import copy
import numpy as np


@dataclass(frozen=True)
class Edge:
    source: int
    target: int
    weight: float
    delay: int = 0


@dataclass(frozen=True)
class Coincidence:
    first: int  # index into feedforward edges
    second: int
    weight: float


@dataclass(frozen=True)
class Config:
    zones: int = 4
    sources_per_zone: int = 64
    populations: int = 256
    dt_ms: float = 1.0
    trace_tau_ms: float = 5.0
    membrane_decay: float = 0.70
    threshold: float = 1.0
    refractory_ticks: int = 2
    max_delay: int = 4


class Compiler:
    def __init__(self, cfg, edges, pairs=(), recurrent=(), population_zones=None):
        self.cfg = cfg
        self.edges, self.pairs, self.recurrent = tuple(edges), tuple(pairs), tuple(recurrent)
        n = cfg.zones * cfg.sources_per_zone
        p = cfg.populations
        if min(cfg.zones, cfg.sources_per_zone, p) < 1 or cfg.dt_ms != 1 or cfg.trace_tau_ms <= 0 or cfg.max_delay < 0 or not 0 <= cfg.membrane_decay < 1 or cfg.threshold <= 0 or cfg.refractory_ticks < 0:
            raise ValueError('invalid configuration')
        for e in self.edges:
            if not (0 <= e.source < n and 0 <= e.target < p and 0 <= e.delay <= cfg.max_delay and np.isfinite(e.weight)):
                raise ValueError('invalid feedforward edge')
        for e in self.recurrent:
            if not (0 <= e.source < p and 0 <= e.target < p and e.delay == 1 and np.isfinite(e.weight)):
                raise ValueError('recurrent edges must have delay=1')
        for pair in self.pairs:
            if not (0 <= pair.first < len(self.edges) and 0 <= pair.second < len(self.edges) and pair.first != pair.second and np.isfinite(pair.weight) and pair.weight >= 0):
                raise ValueError('invalid coincidence')
            a, b = self.edges[pair.first], self.edges[pair.second]
            if a.target != b.target or a.source // cfg.sources_per_zone == b.source // cfg.sources_per_zone:
                raise ValueError('coincidence needs two different zones and one target')
        self.population_zones = np.asarray(population_zones if population_zones is not None else np.arange(p) % cfg.zones, dtype=int)
        if self.population_zones.shape != (p,) or np.any((self.population_zones < 0) | (self.population_zones >= cfg.zones)):
            raise ValueError('invalid population zones')
        self.src = np.array([e.source for e in self.edges], dtype=int)
        self.dst = np.array([e.target for e in self.edges], dtype=int)
        self.weight = np.array([e.weight for e in self.edges], dtype=float)
        self.delay = np.array([e.delay for e in self.edges], dtype=int)
        self.pair_a = np.array([x.first for x in self.pairs], dtype=int)
        self.pair_b = np.array([x.second for x in self.pairs], dtype=int)
        self.pair_w = np.array([x.weight for x in self.pairs], dtype=float)
        self.rec_src = np.array([e.source for e in self.recurrent], dtype=int)
        self.rec_dst = np.array([e.target for e in self.recurrent], dtype=int)
        self.rec_w = np.array([e.weight for e in self.recurrent], dtype=float)
        self.reset()

    def reset(self):
        self.tick = 0
        self.history = np.zeros((self.cfg.max_delay + 1, self.cfg.zones * self.cfg.sources_per_zone), dtype=np.uint8)
        self.trace = np.zeros(len(self.edges))
        self.voltage = np.zeros(self.cfg.populations)
        self.refractory = np.zeros(self.cfg.populations, dtype=int)
        self.last = np.zeros(self.cfg.populations, dtype=np.uint8)

    def snapshot(self):
        return copy.deepcopy({k: getattr(self, k) for k in ('tick','history','trace','voltage','refractory','last')})

    def restore(self, state):
        for k, v in copy.deepcopy(state).items():
            setattr(self, k, v)

    def step(self, spikes, act):
        cfg = self.cfg
        x = np.asarray(spikes)
        if x.shape != (cfg.zones, cfg.sources_per_zone) or not np.all((x == 0) | (x == 1)):
            raise ValueError('expected binary [zones,sources] input')
        if act.tick != self.tick:
            raise ValueError('chemistry/compiler tick mismatch')
        ring = self.tick % len(self.history)
        self.history[ring] = x.ravel()
        arrivals = self.history[(ring - self.delay) % len(self.history), self.src].astype(float)
        release = act.release[self.src // cfg.sources_per_zone]
        # Traces are traces of qualified arrivals; cap repeated activity.
        qualified = arrivals * release
        self.trace = np.minimum(1.0, np.exp(-cfg.dt_ms / cfg.trace_tau_ms) * self.trace + qualified)
        e = np.zeros(cfg.populations); i = np.zeros_like(e); q = np.zeros_like(e)
        weighted = qualified * self.weight
        np.add.at(e, self.dst, np.maximum(weighted, 0))
        np.add.at(i, self.dst, np.maximum(-weighted, 0))
        # Require a fresh arrival: old traces alone cannot repeatedly create coincidences.
        fresh = np.maximum(arrivals[self.pair_a], arrivals[self.pair_b])
        pair_feature = self.trace[self.pair_a] * self.trace[self.pair_b] * fresh
        coincidences = self.pair_w * pair_feature
        np.add.at(q, self.dst[self.pair_a], coincidences)
        rec = self.rec_w * self.last[self.rec_src] * act.release[self.population_zones[self.rec_src]]
        np.add.at(e, self.rec_dst, np.maximum(rec, 0))
        np.add.at(i, self.rec_dst, np.maximum(-rec, 0))
        z = self.population_zones
        current = act.excitation[z] * e - act.inhibition[z] * i + act.coincidence[z] * q
        eligible = self.refractory == 0
        self.voltage = np.where(eligible, np.clip(cfg.membrane_decay * self.voltage + current, -2, 4), 0.0)
        out = (eligible & (self.voltage >= cfg.threshold * act.threshold[z])).astype(np.uint8)
        self._observe_local(qualified, pair_feature, eligible, out)
        self.voltage[out == 1] = 0
        self.refractory = np.maximum(0, self.refractory - 1)
        self.refractory[out == 1] = cfg.refractory_ticks
        self.last = out.copy()
        self.tick += 1
        return out

    def _observe_local(self, qualified, pair_feature, eligible, out):
        pass
