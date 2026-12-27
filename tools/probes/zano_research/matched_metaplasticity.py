"""Bounded selected-only W47-inspired controller for detached matched audit.

No native owner, evaluation score, task/environment ID, or counterfactual
arm update is accepted. Choice is made from measured input context before
the actual teacher is available. Only the chosen probe utility can update
its ledger.
"""
from collections import OrderedDict, Counter
from dataclasses import dataclass
import math

import torch

ARMS=("history","dual","history_chemical","dual_chemical")


@dataclass(frozen=True)
class Choice:
    context: tuple
    arm: str
    probe: bool
    visit: int


@dataclass
class _Cell:
    choices: tuple
    visits: int=0
    probes: int=0
    incumbent: str="history"

    def __post_init__(self):
        self.count={a:0 for a in self.choices}
        self.value={a:0. for a in self.choices}
        self.selected_at={a:-1 for a in self.choices}


class Selector:
    """Finite per-context selected-only experiments, no unobserved values."""
    def __init__(self):
        self.cells={}
        self.pending=None
        self.selected=Counter()

    def choose(self, *, ticks, first_gain, late_gain):
        if (self.pending is not None or type(ticks) is not int or not 1<=ticks<=33
                or any(type(x) not in (int,float) or not math.isfinite(x) or
                       not 0<=x<=1 for x in (first_gain,late_gain))):
            raise ValueError("unmatched or invalid observed context")
        contrast=first_gain-late_gain
        key=(ticks<=5,1 if contrast>.12 else -1 if contrast<-.12 else 0)
        cell=self.cells.setdefault(key,_Cell(ARMS if key[1] else ARMS[:2]))
        cell.visits+=1
        probe=cell.visits%2==0 and cell.probes<32
        arm=cell.incumbent
        if probe:
            cell.probes+=1
            if min(cell.count.values())<2:
                arm=min(cell.choices,key=lambda a:cell.count[a])
            elif cell.probes%8==0:
                arm=min(cell.choices,key=lambda a:cell.selected_at[a])
            cell.selected_at[arm]=cell.probes
        self.selected[arm]+=1
        self.pending=Choice(key,arm,probe,cell.visits)
        return self.pending

    def complete(self, choice, utility=None):
        if choice is not self.pending or type(choice) is not Choice:
            raise ValueError("wrong or replayed selection receipt")
        if choice.probe:
            if type(utility) not in (int,float) or not math.isfinite(utility) or not -4<=utility<=4:
                raise ValueError("measured selected probe utility required")
        elif utility is not None:
            raise ValueError("no utility outside probe budget")
        cell=self.cells[choice.context]
        if choice.probe:
            n=cell.count[choice.arm]
            cell.value[choice.arm]=utility if n==0 else .7*cell.value[choice.arm]+.3*utility
            cell.count[choice.arm]+=1
            # A context can exhaust its finite budget before all arms qualify.
            if min(cell.count.values())>=2:
                best=max(cell.choices,key=lambda a:cell.value[a])
                if cell.value[best]>cell.value[cell.incumbent]+.00015:
                    cell.incumbent=best
        self.pending=None

    def report(self):
        if self.pending is not None:
            raise ValueError("unsettled probe")
        return {"selected":dict(self.selected),"contexts":{
            f"{int(k[0])}:{k[1]}":{"visits":v.visits,"probes":v.probes,"incumbent":v.incumbent,
                                  "counts":dict(v.count),"ema":dict(v.value)}
            for k,v in self.cells.items()}}


@dataclass
class _Remap:
    label:int
    challenged:int|None=None
    count:int=0
    lease:int=0


class RemapBook:
    """Bounded observed sparse-source conflict release, not context labeling."""
    def __init__(self):
        self.keys=OrderedDict()
        self.confirmed=0

    def strength(self,key,label,base):
        if (type(base) not in (int,float) or not 0<=base<=.8
                or type(label) is not int or label not in (0,1)):
            raise ValueError("bounded reward protection")
        if key is None:
            return base,"unkeyed"
        if (type(key) is not tuple or len(key)!=2 or any(type(x) is not int for x in key)
                or key[0] not in (0,1) or not 0<=key[1]<18):
            raise ValueError("observed sparse-source key")
        state=self.keys.pop(key,_Remap(label))
        self.keys[key]=state
        if len(self.keys)>32:
            self.keys.popitem(last=False)
        if label!=state.label:
            state.lease=0
            if state.challenged==label:
                state.count+=1
            else:
                state.challenged=label
                state.count=1
            if state.count>=2:
                state.label=label
                state.challenged=None
                state.count=0
                state.lease=2
                self.confirmed+=1
                return 0.,"confirmed"
            return .15*base,"challenge"
        state.challenged=None
        state.count=0
        if state.lease:
            state.lease-=1
            return .15*base,"lease"
        return base,"normal"


class Consensus:
    """Signed contact memory from the actual accepted grid movement only."""
    def __init__(self, weights):
        self.signed=torch.zeros_like(weights)
        self.importance=torch.zeros_like(weights)

    def protect(self, traces, target, teaching, strength):
        if not 0<=strength<=.8:
            raise ValueError("bounded strength")
        # No recurrent payer/reliability assignment: recurrent unchanged.
        conflict=self.signed*teaching[target]<0.
        agreement=(self.signed.abs()/(self.importance+1e-8)).clamp(0,1)
        return (traces[0]*(1.-strength*conflict*agreement),traces[1])

    def observe_actual(self,before,after):
        change=after-before
        self.signed.mul_(.985).add_(change)
        self.importance.mul_(.985).add_(change.abs())
