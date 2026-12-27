"""Wave47 causal metaplasticity, shared eligibility banks, bounded measured arbitration.

No evaluation labels, regime names, future feedback or counterfactual weight
updates enter this policy. The experiment may replay already observed inputs
to measure the effect of the *one* real native update.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
import math
import numpy as np
from plasticity_credit import CreditRouter, CreditPolicy, Proposal, _array

ARMS = ("history", "dual", "history_chemical", "dual_chemical")


@dataclass(frozen=True)
class MetaPolicy:
    probe_interval: int = 2
    probes_per_context: int = 32
    max_anchors: int = 16
    min_samples: int = 2
    refresh_interval: int = 8
    ema: float = .30
    hysteresis: float = .00015
    contrast_threshold: float = .12
    retention_penalty: float = .5
    base_protection: float = .20
    max_protection: float = .80
    remap_confirm: int = 2
    remap_lease: int = 2
    conflict_scale: float = .15

    def __post_init__(self):
        ints = (self.probe_interval,self.probes_per_context,self.max_anchors,
                self.min_samples,self.refresh_interval,self.remap_confirm,self.remap_lease)
        if any(type(x) is not int or x < 1 for x in ints):
            raise ValueError("integer policy domain")
        if (self.probe_interval > 16 or self.probes_per_context > 128
                or self.max_anchors > 64 or self.min_samples > 8
                or self.refresh_interval > 64 or self.remap_confirm > 8 or self.remap_lease > 8):
            raise ValueError("policy bounds")
        floats = (self.ema,self.hysteresis,self.contrast_threshold,
                  self.retention_penalty,self.base_protection,self.max_protection,
                  self.conflict_scale)
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in floats):
            raise ValueError("finite policy")
        if not (0 < self.ema <= 1 and 0 <= self.hysteresis <= .1
                and 0 < self.contrast_threshold < 1 and 0 <= self.retention_penalty <= 2
                and 0 <= self.base_protection <= self.max_protection < 1
                and 0 <= self.conflict_scale <= 1):
            raise ValueError("policy bounds")


@dataclass(frozen=True)
class Context:
    long: bool
    contrast: int # cue gain relative to later observed input gain: -1/0/+1
    def __post_init__(self):
        if type(self.long) is not bool or type(self.contrast) is not int or self.contrast not in (-1,0,1):
            raise ValueError("context")


@dataclass
class _Estimate:
    n: int = 0
    value: float = 0.


@dataclass
class _Cell:
    visits: int = 0
    probes: int = 0
    incumbent: str = "history"
    estimates: dict = field(default_factory=dict)
    risk: float = 0.


@dataclass(frozen=True)
class Decision:
    serial: int
    context: Context
    arm: str
    probe: bool
    reason: str
    base_strength: float


class MetaArbiter:
    """Only probed *executed* arms get observations. Six bounded contexts,
    history default, exploration only on probe slots, periodic refresh.
    A probe cap never replenishes. Unprobed visits use current incumbent.
    """
    def __init__(self, policy=MetaPolicy(), adaptive=True, key_gate=True):
        if type(policy) is not MetaPolicy or type(adaptive) is not bool or type(key_gate) is not bool:
            raise ValueError("policy")
        self.policy, self.adaptive, self.key_gate = policy, adaptive, key_gate
        self.cells = {}
        self.serial = 0
        self.pending = None

    def choose(self, context, probe_available):
        if type(context) is not Context or type(probe_available) is not bool or self.pending is not None:
            raise ValueError("unmatched decision")
        p = self.policy
        c = self.cells.setdefault(context,_Cell())
        # Neutral contrast gives no justification to test a redundant chemical arm.
        arms = ARMS if context.contrast else ARMS[:2]
        c.visits += 1
        self.serial += 1
        probe = (self.adaptive and probe_available and c.probes < p.probes_per_context
                 and (c.visits-1)%p.probe_interval == 0)
        arm, reason = c.incumbent, "incumbent"
        if not self.adaptive:
            arm, reason = "history", "history_anchor"
        elif probe:
            missing = [a for a in arms if c.estimates.get(a,_Estimate()).n < p.min_samples]
            if missing:
                arm, reason = min(missing,key=lambda a:(c.estimates.get(a,_Estimate()).n,arms.index(a))), "qualification"
            elif c.probes % p.refresh_interval == 0:
                arm = min(arms,key=lambda a:(c.estimates[a].n,arms.index(a)))
                reason = "refresh"
            else:
                arm, reason = c.incumbent, "measured_incumbent"
        strength = min(p.max_protection, p.base_protection + c.risk*(p.max_protection-p.base_protection))
        if not self.key_gate: strength = 0.
        d = Decision(self.serial,context,arm,probe,reason,strength)
        self.pending = d
        return d

    def settle(self, decision, current_gain=None, old_gain=None):
        if decision is not self.pending:
            raise ValueError("unmatched decision receipt")
        if decision.probe:
            if current_gain is None or not math.isfinite(current_gain) or abs(current_gain)>4:
                raise ValueError("measured normalized gain required")
            if old_gain is not None and (not math.isfinite(old_gain) or abs(old_gain)>4):
                raise ValueError("retention gain")
        elif current_gain is not None or old_gain is not None:
            raise ValueError("unmeasured visit")
        c = self.cells[decision.context]
        p = self.policy
        if decision.probe:
            loss = max(0.,-old_gain) if old_gain is not None else 0.
            utility = current_gain-p.retention_penalty*loss
            e = c.estimates.setdefault(decision.arm,_Estimate())
            e.value = utility if not e.n else (1-p.ema)*e.value+p.ema*utility
            e.n += 1
            c.probes += 1
            if old_gain is not None:
                risk = min(1.,loss/(abs(current_gain)+loss+1e-8))
                c.risk = (1-p.ema)*c.risk+p.ema*risk
            incumbent = c.estimates.get(c.incumbent)
            if e.n >= p.min_samples and (incumbent is None
                    or (incumbent.n>=p.min_samples and e.value>incumbent.value+p.hysteresis)):
                c.incumbent = decision.arm
        self.pending = None


@dataclass
class _Key:
    stable: np.ndarray
    pending: np.ndarray | None = None
    challenges: int = 0
    release_visits: int = 0


class RemapMemory:
    """Bounded key-local teacher history. Key is observed input identity,
    not task label. Current credit is considered only at reward time.
    A single contradiction relaxes old protection; consistent repetitions
    confirm replacement. Not a classifier of noise versus genuine remap.
    """
    def __init__(self, policy=MetaPolicy()):
        self.policy = policy
        self.keys = OrderedDict()

    def assess(self,key,credit,strength):
        p = self.policy
        if key is not None and (type(key) is not int or key<0):
            raise ValueError("key")
        if (not math.isfinite(strength) or not 0<=strength<=p.max_protection
                or not isinstance(credit,np.ndarray) or credit.ndim!=1
                or credit.dtype!=np.float32 or not np.isfinite(credit).all()):
            raise ValueError("remap inputs")
        if key is None or not np.any(credit):
            return strength,"unkeyed"
        signature = np.sign(credit).astype(np.int8)
        entry = self.keys.get(key)
        if entry is None:
            self.keys[key] = _Key(signature.copy())
            if len(self.keys)>p.max_anchors: self.keys.popitem(last=False)
            return strength,"new_key"
        self.keys.move_to_end(key)
        if np.array_equal(signature,entry.stable):
            entry.pending = None
            entry.challenges = 0
            if entry.release_visits:
                entry.release_visits -= 1
                return strength*p.conflict_scale,"remap_lease"
            return strength,"consistent"
        if entry.pending is not None and np.array_equal(entry.pending,signature):
            entry.challenges += 1
        else:
            entry.pending = signature.copy()
            entry.challenges = 1
        if entry.challenges>=p.remap_confirm:
            entry.stable = signature.copy()
            entry.pending = None
            entry.challenges = 0
            entry.release_visits = p.remap_lease
            return 0.,"confirmed_remap"
        return strength*p.conflict_scale,"challenge"


class SharedTraceRouter(CreditRouter):
    """Single shared bank for all four arms, O(contacts) memory. History is
    the exact Wave46 online native mean. Chemical history is the running mean
    of event-time gated fast trace, with saturated evidence never recreated.
    """
    def __init__(self, targets,masks,policy=CreditPolicy()):
        super().__init__(targets,masks,"full",policy)

    def reset_episode(self):
        super().reset_episode()
        self.chem_fast = self._zeros()
        self.chem_slow = self._zeros()
        self.chem_history = self._zeros()
        self.arm = None
        self.strength = 0.

    @property
    def retained_bytes(self):
        return super().retained_bytes+sum(a.nbytes for g in
            (self.chem_fast,self.chem_slow,self.chem_history) for a in g)

    def configure(self,arm,strength):
        if (self.pending or self.arm is not None or not self.observations or arm not in ARMS
                or not math.isfinite(strength) or not 0<=strength<1):
            raise ValueError("arm configuration")
        self.arm,self.strength = arm,strength

    def observe(self,tick,traces,zone_gain):
        if (self.pending or self.arm is not None or type(tick) is not int
                or tick!=self.last_tick+1 or len(traces)!=2):
            raise ValueError("observation order")
        values = tuple(_array(t,ref.shape,0,8) for t,ref in zip(traces,self.targets))
        gain = _array(zone_gain,(self.targets[0].shape[0],),0,1)
        p = self.policy
        gates = (p.energy_floor+(1-p.energy_floor)*gain[:,None,None],
                 p.energy_floor+(1-p.energy_floor)*float(gain.mean()))
        for i,t in enumerate(values):
            event = np.maximum(t-np.float32(.85)*self.latest[i],0.)
            event *= self.masks[i]
            self.history[i][:] += (t-self.history[i])/(self.observations+1)
            self.fast[i][:] = .85*self.fast[i]+event
            self.slow[i][:] = p.slow_decay*self.slow[i]+event
            event *= gates[i]
            self.chem_fast[i][:] = .85*self.chem_fast[i]+event
            self.chem_slow[i][:] = p.slow_decay*self.chem_slow[i]+event
            self.chem_history[i][:] += (self.chem_fast[i]-self.chem_history[i])/(self.observations+1)
            self.latest[i][:] = t
        self.last_tick=tick
        self.observations+=1

    def propose(self,credit,learning_rate,da_gain,nmda_gain):
        if self.pending or self.arm is None or not self.observations:
            raise ValueError("unconfigured observed reward")
        credit=_array(credit,(self.n,),-1e3,1e3)
        if not (math.isfinite(learning_rate) and 0<learning_rate<=1
                and math.isfinite(da_gain) and .25<=da_gain<=2
                and math.isfinite(nmda_gain) and .1<=nmda_gain<=2):
            raise ValueError("native gain domain")
        p=self.policy
        if self.arm=="history": src=self.history
        elif self.arm=="history_chemical": src=self.chem_history
        elif self.arm=="dual":
            src=tuple((1-p.slow_mix)*f+p.slow_mix*s for f,s in zip(self.fast,self.slow))
        else:
            src=tuple((1-p.slow_mix)*f+p.slow_mix*s for f,s in zip(self.chem_fast,self.chem_slow))
        traces=[]; raw=routed=opposed=suppressed=0.
        for i,t in enumerate(src):
            t=t.copy(); t*=self.masks[i]
            dc=credit[self.targets[i]]
            coefficient=learning_rate*da_gain*(nmda_gain if i else 1.)
            mass=np.abs(t.astype(np.float64)*dc)*coefficient
            raw+=float(mass.sum())
            conflict=self.signed[i]*dc<0.
            opposed+=float(mass[conflict].sum())
            consensus=np.clip(np.abs(self.signed[i])/(self.importance[i]+1e-8),0.,1.)
            t*=1-self.strength*conflict*consensus
            newmass=float((np.abs(t.astype(np.float64)*dc)*coefficient).sum())
            routed+=newmass; suppressed+=max(0.,float(mass.sum())-newmass)
            traces.append(t)
        scale=min(p.max_scale,p.budget/routed) if routed else 0.
        self.pending=True
        return Proposal(tuple(traces),scale,raw,routed,routed*scale,opposed,suppressed)
