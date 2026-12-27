"""Isolated Wave46 native learn adapter (CPU FP32, fixed topology, batch 1).
No trainer hook. Owns a private mesh copy, pins the native source, passes
routed traces to the original learn method rather than rewriting weights.
"""
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch
from ziwago.cortex import moe_cortex as _native
from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshChemicalSnapshot
from native_dual_time import _execution_context_supported, _OWNER_FIELDS
from plasticity_credit import CreditRouter, CreditPolicy

NATIVE_SOURCE_SHA256 = "782f9d260f5acc81bd7e17e514b2cd44c543c3f2f6ad307fbac036d5b2decb3b"
_INTEGRATE = CorticalSynapticMesh.integrate
_LEARN = CorticalSynapticMesh.learn


@lru_cache(maxsize=1)
def _source():
    if hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest() != NATIVE_SOURCE_SHA256:
        raise ValueError("unqualified native source")


@dataclass(frozen=True)
class Receipt:
    scale: float
    raw_mass: float
    routed_mass: float
    proposed_mass: float
    actual_l1: float
    actual_l2: float
    recurrent_l1: float
    opposed_mass: float
    suppressed_mass: float
    routing_ns: int
    native_learn_ns: int


class NativeCreditSession:
    def __init__(self, owner, mode="full", policy=CreditPolicy()):
        _source()
        if (type(owner) is not CorticalSynapticMesh or set(vars(owner)) != _OWNER_FIELDS
                or owner.last_tick_id != -1 or owner.total_steps != 0
                or owner.total_updates != 0 or not _execution_context_supported()
                or CorticalSynapticMesh.integrate is not _INTEGRATE
                or CorticalSynapticMesh.learn is not _LEARN):
            raise ValueError("fresh isolated native owner required")
        self._owner = deepcopy(owner)
        self._weights = (self._owner.zone_connection_weights,
                         self._owner.recurrent_connection_weights)
        self._targets = (self._owner.zone_targets, self._owner.recurrent_targets)
        self._traces = (self._owner.eligibility, self._owner.recurrent_eligibility)
        for t, w, e in zip(self._targets, self._weights, self._traces):
            if (t.device.type != "cpu" or t.dtype != torch.long
                    or w.device.type != "cpu" or w.dtype != torch.float32
                    or e.device.type != "cpu" or e.dtype != torch.float32
                    or w.requires_grad or e.requires_grad or not bool(torch.isfinite(w).all())
                    or bool((w < 0).any()) or bool((w > 1).any())
                    or bool((e != 0).any())):
                raise ValueError("native tensor domain")
            sums = w.sum(-1)
            if not bool(((sums == 0) | ((sums-1).abs() <= 2e-6)).all()):
                raise ValueError("native normalized rows")
        if (self._owner.population_state.shape != (1, owner.n_population)
                or self._owner.population_state.dtype != torch.float32
                or self._owner.population_state.device.type != "cpu"
                or bool((self._owner.population_state != 0).any())):
            raise ValueError("fresh B1 state")
        self.router = CreditRouter(tuple(t.numpy() for t in self._targets),
                                   tuple(w.numpy() > 0 for w in self._weights), mode, policy)
        self.routing_ns = 0
        self.native_integrate_ns = 0
        self._rewarded = False

    def _guard(self):
        if (not _execution_context_supported()
                or CorticalSynapticMesh.integrate is not _INTEGRATE
                or CorticalSynapticMesh.learn is not _LEARN):
            raise ValueError("native execution domain")
        o = self._owner
        for actual, expected in zip((o.zone_targets, o.recurrent_targets,
                o.zone_connection_weights, o.recurrent_connection_weights,
                o.eligibility, o.recurrent_eligibility),
                self._targets+self._weights+self._traces):
            if actual is not expected:
                raise ValueError("owner storage drift")
        for t, saved, w, mask in zip(self._targets, self.router.targets,
                                    self._weights, self.router.masks):
            if not np.array_equal(t.numpy(), saved) or not np.array_equal(w.numpy() > 0, mask):
                raise ValueError("topology changed")

    def reset_episode(self):
        self._guard()
        self.router.reset_episode()
        self._owner.population_state.zero_()
        for e in self._traces:
            e.zero_()
        self._rewarded = False

    @torch.no_grad()
    def step(self, spikes, zone_weights, chemistry):
        self._guard()
        if self._rewarded:
            raise ValueError("reset after reward")
        o = self._owner
        tick = o.last_tick_id + 1
        if (type(chemistry) is not MeshChemicalSnapshot or chemistry.tick_id != tick
                or spikes.device.type != "cpu" or spikes.dtype != torch.float32
                or spikes.shape != (o.n_zones, 1, o.n_population)
                or zone_weights.device.type != "cpu" or zone_weights.dtype != torch.float32
                or chemistry.zone_state.device.type != "cpu"
                or chemistry.zone_state.dtype != torch.float32
                or bool((spikes < 0).any()) or bool((spikes > 2).any())):
            raise ValueError("CPU B1 tick contract")
        start = perf_counter_ns()
        frame = o.integrate(spikes, zone_weights, chemistry, tick)
        self.native_integrate_ns += perf_counter_ns()-start
        start = perf_counter_ns()
        self.router.observe(tick, tuple(e.numpy() for e in self._traces),
                            frame.local_chemical_gain.numpy())
        self.routing_ns += perf_counter_ns()-start
        return frame

    @torch.no_grad()
    def reward(self, credit, sample):
        self._guard()
        o = self._owner
        if (self._rewarded or type(sample) is not _native.MeshPlasticitySample
                or sample.tick_id != o.last_tick_id or credit.device.type != "cpu"
                or credit.dtype != torch.float32 or credit.shape != (o.n_population,)):
            raise ValueError("reward must match last observed tick, once")
        start = perf_counter_ns()
        da = max(.25, min(2., .5+sample.da_phasic))
        p = self.router.propose(credit.detach().numpy(), o.learning_rate, da, sample.nmda_gain)
        before = tuple(w.clone() for w in self._weights)
        z, r = (torch.from_numpy(t) for t in p.traces)
        routing_ns = perf_counter_ns()-start
        start = perf_counter_ns()
        norm = o.learn(credit.unsqueeze(0), eligibility_by_tick=(z,),
                       recurrent_eligibility_by_tick=(r,),
                       plasticity_by_tick=(sample,), task_modulation=p.scale)
        learn_ns = perf_counter_ns()-start
        start = perf_counter_ns()
        ds = tuple(w-b for w, b in zip(self._weights, before))
        self._guard()
        for w in self._weights:
            s = w.sum(-1)
            if not bool(torch.isfinite(w).all() and ((s == 0) | ((s-1).abs() <= 2e-6)).all()):
                raise AssertionError("native normalization")
        self.router.settle(tuple(d.numpy() for d in ds))
        self._rewarded = True
        routing_ns += perf_counter_ns()-start
        self.routing_ns += routing_ns
        return Receipt(p.scale, p.raw_mass, p.routed_mass, p.proposed_mass,
                       sum(float(d.abs().sum()) for d in ds), norm,
                       float(ds[1].abs().sum()), p.opposed_mass, p.suppressed_mass,
                       routing_ns, learn_ns)

    @property
    def next_tick(self):
        return self._owner.last_tick_id+1

    def snapshot(self):
        """Detached evaluation copy; cannot alter owner or temporal memory."""
        self._guard()
        return deepcopy(self._owner)
