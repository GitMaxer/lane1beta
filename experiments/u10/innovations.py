"""A stochastic common input with no command port; equal-observation controls."""
from collections import Counter
from dataclasses import replace
import json
import numpy as np
from hkb import Joint, TemporalMemory, detect_innovation
from hkb.witness import Request
from ..u07.samples import cases
from .lab import Lab, LAWS, TICKS

KINDS = ("linear", "square", "absent", "late", "future", "shift", "early", "bypass")


class Disturbance(Lab):
    def __init__(self, seed, scenario):
        super().__init__(seed, "delayed", release=1, bypass=scenario == "bypass")
        self.scenario = scenario
        rng = self.rng(12)
        self.delay_y = int(rng.integers(1, 6))
        self.loading = rng.choice([-1., 1.], 5)*rng.uniform(.09, .17, 5)
        self.episodes = self.schedule.opening+self.schedule.frontier+self.schedule.audits

    def disturbance(self, index, stage):
        # Exogenous innovations are keyed by episode ordinal, not the commands.
        z = self.rng(13, index).uniform(-.45, .45, TICKS)
        for t in range(1, len(z)):
            z[t] += .57*z[t-1]
        power = 2 if self.scenario == "square" else 1
        lag = self.delay_y
        y = np.zeros(TICKS)
        if self.scenario == "future":
            y[:-lag] = z[lag:]
        else:
            y[lag:] = z[:-lag]**power
        if self.scenario == "shift" and stage == "audit":
            y *= -1
        return np.column_stack((.22*y, z[:, None]*self.loading))

    def read(self, q):
        packet = super().read(q)
        if isinstance(q, Request) or self.scenario == "absent":
            return packet
        if self.scenario == "bypass" and q.route == "bypass":
            return packet
        perturbation = self.disturbance(self.episodes.index(q.commands), q.stage)
        gain = 1 if self.scenario == "late" else q.polarity
        return replace(packet, values=packet.values+gain*perturbation)

    def blind(self):
        commands, _ = self.hidden()
        episodes = [self._outputs(w, "test")[0]+self.disturbance(100+i, "test")
                    for i, w in enumerate(commands)]
        data = np.vstack(episodes)
        data += self.rng(14).normal(0., .0002, size=data.shape)
        drive = self.rng(15).uniform(.9, 1.1, len(data))
        readings = {"drive": ("1", drive, np.zeros(len(data)))}
        for j, law in enumerate(LAWS):
            base = (j+1)*drive
            readings[law.head] = "1", base*(1+data[:, j]), .0002*base
        joint = Joint(LAWS, cases(LAWS, f"blind{self.seed}", readings, hide=LAWS[0].head))
        return joint, commands, readings[LAWS[0].head][1]


def trial(seed):
    base = Lab(seed, "delayed")
    memory = TemporalMemory().learn(base.schedule, base.read, seed=seed)
    parent = memory.history[-1]
    result = {}
    if not parent.accepted:
        return dict(seed=seed, status=parent.status, results=result)
    for k in KINDS:
        world = Disturbance(seed, k)
        decision = detect_innovation(parent, world.schedule, world.read, seed=seed)
        model = decision.candidate
        row = dict(status=decision.status, actual=world.delay_y,
                   lag=model.lag if model else None, power=model.power if model else None,
                   bias=max((v for _, v in decision.bias), default=0.))
        if k in ("linear", "square"):
            joint, x, y = world.blind()
            baseline = np.array(joint.target.base)
            old = baseline*(1+parent.forecast(x).ravel())
            pred = decision.read(memory, joint, x) if decision.status == "predictive" else old
            row.update(before=float(np.mean(abs(y-old)/baseline)),
                       after=float(np.mean(abs(y-pred)/baseline)))
        result[k] = row
    return dict(seed=seed, status=parent.status, results=result)


def run():
    rows = [trial(i) for i in range(10500, 10520)]
    summary = {}
    for k in KINDS:
        batch = [r["results"][k] for r in rows if r["results"]]
        summary[k] = dict(status=dict(Counter(r["status"] for r in batch)), n=len(batch))
        if k in ("linear", "square"):
            summary[k].update(exact=sum(r["status"] == "predictive" and r["lag"] == r["actual"]
                                        and r["power"] == (2 if k == "square" else 1) for r in batch),
                              before=float(np.mean([r["before"] for r in batch])),
                              after=float(np.mean([r["after"] for r in batch])))
    return dict(summary=summary, paired=rows)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
