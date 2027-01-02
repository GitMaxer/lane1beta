"""Frozen out-of-family stress plus a pair indistinguishable before final scoring."""
import json
import numpy as np
from hkb.offspring import discover_children, screen_transfer
from .study import metrics, METRICS
from .worlds import World

NOVEL = ("gaussian", "ring", "ramp")
PAIR = ("stable", "after_probes")
POLICIES = ("unscreened", "targeted")


class Shift(World):
    def signal(self, x, stage, rng):
        u, v = (x-self.center).T/self.radius
        c, s = self.direction
        a, b = c*u+s*v, -s*u+c*v
        if self.kind == "gaussian":
            effect = np.exp(-.5*((a/.82)**2+(b/.46)**2))
        elif self.kind == "ring":
            effect = np.maximum(0., 1-((np.hypot(u, v)-.91)/.31)**2)
        elif self.kind == "ramp":
            effect = ((abs(a) < 1.) & (abs(b) < .75))*(1+.4*a-.2*b)
        else:
            effect = np.maximum(0., 1-u**2-v**2)
            if self.kind == "after_probes" and stage == 4:
                effect *= -1.
        return self.amplitude*effect


def trial(seed, kind):
    w = Shift(seed, kind)
    archive = w.archive()
    f = discover_children(archive, mode="flexible")
    raw = f.audit(w.block(1), w.block(2))
    menu = w.block(3).sample
    screened = screen_transfer(raw, menu.inputs, menu.source, menu.outputs.__getitem__)
    test = w.block(4)
    results = [raw.transfer(test), screened.transfer(test)]
    header = (seed, len(archive.events), round(results[0].performance.rms_before**2, 15),
              sum(len(r.indices) for r in screened.probes))
    return (header, metrics(raw, results[0]), metrics(screened, results[1])), screened


def summary(rows):
    n = sum(r[0][1] for r in rows)
    out = dict(collisions=n, parent_rms=float(np.sqrt(np.mean([r[0][2] for r in rows]))),
               queries=sum(r[0][3] for r in rows))
    for j, k in enumerate(POLICIES, 1):
        m = dict(zip(METRICS, map(sum, zip(*(r[j] for r in rows)))))
        m["rms"] = float(np.sqrt(m.pop("mse")/len(rows)))
        m["rate"] = m["credited"]/n if n else None
        out[k] = m
    return out


def interval(paired, i, j):
    n = len(next(iter(paired.values())))
    draw = np.random.default_rng(13991).integers(n, size=(4000, n))
    numer = np.sum([[r[i][j] for r in rows] for rows in paired.values()], axis=0)
    denom = np.sum([[r[0][1] for r in rows] for rows in paired.values()], axis=0)
    return np.quantile(numer[draw].sum(axis=1)/denom[draw].sum(axis=1), [.025, .975]).tolist()


def run():
    paired = {k: [] for k in NOVEL+PAIR}
    for seed in range(13200, 13216):
        for k in NOVEL+PAIR:
            row, decision = trial(seed, k)
            paired[k].append(row)
            if k == "stable":
                first = decision
            if k == "after_probes":
                assert first == decision
    groups = {k: paired[k] for k in NOVEL}
    return dict(columns=(("seed", "collisions", "parent_mse", "queries"), *POLICIES),
                metrics=METRICS, by_case={k: summary(v) for k, v in paired.items()},
                novel=summary(sum(groups.values(), [])), interval=interval(groups, 2, 7),
                paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
