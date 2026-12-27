"""Wave 38: bounded, causal contextual compute-mode arbitration.

Only observed elapsed cost of the selected exact replay is recorded.
No learned rule may authorize reuse, approximate state or skip a trace tick.
Time/tick is hardware cost, not ATP consumption or biological energy.
"""
from dataclasses import dataclass,field
from collections import deque
import math
import statistics

MODES=("full","always","periodic","reserved")


@dataclass(frozen=True)
class Context:
    width: int
    zones: int
    fanout: int
    horizon_bin: int
    density_bin: int
    retention_bin: int
    gain_bin: int

    def __post_init__(self):
        if (any(type(v) is not int or v<1 for v in (self.width,self.zones,self.fanout))
                or self.fanout>self.width
                or type(self.horizon_bin) is not int or not 0<=self.horizon_bin<=9
                or type(self.density_bin) is not int or not 0<=self.density_bin<=2
                or type(self.retention_bin) is not int or not 0<=self.retention_bin<=1
                or type(self.gain_bin) is not int or not 0<=self.gain_bin<=1):
            raise ValueError("arbitration context")


def context_of(width,zones,fanout,ticks,density,retention,gain):
    if (type(ticks) is not int or not 1<=ticks<=512
            or any(type(v) not in (int,float) or not math.isfinite(v)
                   for v in (density,retention,gain))
            or not 0<=density<=1 or not .35<=retention<=.92 or not 0<=gain<=1):
        raise ValueError("current context features")
    return Context(width,zones,fanout,(ticks-1).bit_length(),
                   0 if density==0 else 1 if density<=.25 else 2,
                   int(retention>=.8),int(gain>=.5))


@dataclass(frozen=True)
class Config:
    min_samples: int=2
    window: int=5
    max_age: int=64
    global_exploration: int=48
    per_context_exploration: int=12
    max_contexts: int=32
    max_decisions: int=4096
    margin: float=.03
    spread_scale: float=.5
    min_dwell: int=2
    drift_ratio: float=1.5
    drift_patience: int=2

    def __post_init__(self):
        fields=(self.min_samples,self.window,self.max_age,self.global_exploration,
                self.per_context_exploration,self.max_contexts,self.max_decisions,
                self.min_dwell,self.drift_patience)
        floats=(self.margin,self.spread_scale,self.drift_ratio)
        if (any(type(v) is not int for v in fields)
                or not 1<=self.min_samples<=self.window<=64
                or not self.window<=self.max_age<=4096
                or not 0<=self.global_exploration<=4096
                or not 0<=self.per_context_exploration<=4096
                or not 1<=self.max_contexts<=512 or not 1<=self.max_decisions<=4096
                or not 0<=self.min_dwell<=64 or not 1<=self.drift_patience<=64
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in floats)
                or not 0<=self.margin<1 or not 0<=self.spread_scale<=4
                or not 1<self.drift_ratio<=10):
            raise ValueError("arbitration config")


@dataclass(frozen=True)
class Decision:
    serial: int
    context: Context
    ticks: int
    mode: str
    reason: str
    exploratory: bool
    # Estimates are a record of PAST observations only.
    estimates: tuple


@dataclass
class _Cell:
    samples: dict=field(default_factory=lambda:{m:deque() for m in MODES})
    exploration: int=0
    incumbent: str="full"
    dwell: int=0
    slow: int=0
    last_mode: str|None=None
    drift_resets: int=0


def _stats(samples,minimum):
    if len(samples)<minimum:return None
    v=[x[1] for x in samples]
    med=statistics.median(v)
    mad=statistics.median(abs(x-med) for x in v)
    return med,mad,len(v)


class Arbiter:
    """Serial one-outstanding-decision controller.
    Cold start = full; bounded alternative exploration. Recent median/MAD
    is an empirical guard, NOT a statistical confidence interval.
    Stale/unknown evidence: fall back to full, not an unchecked guess.
    """
    def __init__(self,config=Config()):
        if type(config) is not Config:raise ValueError("arbitration config")
        self.config=config
        self.cells={}
        self.serial=0
        self.pending=None
        self.exploration=0
        self.drift_resets=0
        self.history=[]

    def _fresh(self,cell):
        for s in cell.samples.values():
            while s and self.serial-s[0][0]>self.config.max_age:s.popleft()

    def choose(self,context,ticks):
        if (type(context) is not Context or type(ticks) is not int or not 1<=ticks<=512
                or (ticks-1).bit_length()!=context.horizon_bin
                or self.pending is not None or self.serial>=self.config.max_decisions):
            raise ValueError("unmatched or invalid arbitration decision")
        c=self.config
        cell=self.cells.get(context)
        if cell is None and len(self.cells)<c.max_contexts:
            cell=self.cells[context]=_Cell()
        explore=False
        if cell is None:
            mode,reason="full","context_capacity"
            estimates=()
        else:
            self._fresh(cell)
            estim={m:_stats(cell.samples[m],c.min_samples) for m in MODES}
            estimates=tuple((m,*estim[m]) for m in MODES if estim[m] is not None)
            if estim["full"] is None:
                mode,reason="full","baseline_missing"
                cell.incumbent="full";cell.dwell=0
            else:
                missing=[m for m in MODES[1:] if estim[m] is None]
                if (missing and self.exploration<c.global_exploration
                        and cell.exploration<c.per_context_exploration):
                    # Round-robin least recently measured alternative, with
                    # deterministic order for ties. Never sample counterfactuals.
                    mode=min(missing,key=lambda m:(len(cell.samples[m]),MODES.index(m)))
                    explore=True;reason="bounded_exploration"
                    self.exploration+=1;cell.exploration+=1
                else:
                    incumbent=cell.incumbent
                    if estim[incumbent] is None:
                        incumbent="full";cell.incumbent="full";cell.dwell=0
                    def lower(m):
                        med,mad,_=estim[m]
                        return max(0.,med-c.spread_scale*mad)
                    def upper(m):
                        med,mad,_=estim[m]
                        return med+c.spread_scale*mad
                    candidates=[m for m in MODES if estim[m] is not None]
                    winner=min(candidates,key=lambda m:(upper(m),MODES.index(m)))
                    if (winner!=incumbent and cell.dwell>=c.min_dwell
                            and upper(winner)<lower(incumbent)*(1-c.margin)):
                        cell.incumbent=winner;cell.dwell=0
                        mode,reason=winner,"measured_switch"
                    else:
                        mode=incumbent;reason="measured_hold"
                    cell.dwell+=1
        decision=Decision(self.serial,context,ticks,mode,reason,explore,estimates)
        self.pending=decision
        return decision

    def observe(self,decision,elapsed_ns):
        if (decision is not self.pending or type(elapsed_ns) is not int
                or not 0<elapsed_ns<=10**15):
            raise ValueError("unmatched selected-mode measurement")
        rate=elapsed_ns/decision.ticks
        cell=self.cells.get(decision.context)
        drift=False
        if cell is not None:
            s=cell.samples[decision.mode]
            old=_stats(s,self.config.min_samples)
            # Consecutive large slowdowns of the same selected mode invalidate
            # context's cost evidence. Budget is NOT reset.
            if old is not None and rate>old[0]*self.config.drift_ratio:
                cell.slow=cell.slow+1 if cell.last_mode==decision.mode else 1
            else:cell.slow=0
            cell.last_mode=decision.mode
            if cell.slow>=self.config.drift_patience:
                for hist in cell.samples.values():hist.clear()
                cell.incumbent="full";cell.dwell=0;cell.slow=0
                cell.drift_resets+=1;self.drift_resets+=1;drift=True
                s=cell.samples[decision.mode]
            s.append((decision.serial,rate))
            while len(s)>self.config.window:s.popleft()
        self.history.append({"serial":decision.serial,"mode":decision.mode,
                             "reason":decision.reason,"exploratory":decision.exploratory,
                             "ns_per_tick":rate,"drift_reset":drift})
        self.pending=None;self.serial+=1
        return drift
