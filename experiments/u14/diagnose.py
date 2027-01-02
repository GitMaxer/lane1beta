"""Diagnostic replay only. No U13 seed participates in U14 scoring."""
import json
import numpy as np
from hkb.offspring import discover_children, screen_transfer
from ..u13.stress import Shift
from ..u13.worlds import World


def trial(seed, kind):
    w = (World if kind in ("overlap", "late") else Shift)(seed, kind)
    f = discover_children(w.archive(), mode="flexible")
    raw = f.audit(w.block(1), w.block(2))
    menu = w.block(3).sample
    screened = screen_transfer(raw, menu.inputs, menu.source, menu.outputs.__getitem__)
    test = w.block(4)
    baseline, filtered = raw.transfer(test), screened.transfer(test)
    x = np.asarray(menu.inputs)
    y, owner = raw.predict(x, units=menu.units, mode=menu.mode, probe=True)
    peak = [i for q in screened.probes for i in q.indices]
    area = np.flatnonzero(owner >= 0)
    error = (menu.outputs-y)**2
    return dict(seed=seed, n=len(f.archive.events), proposals=len(raw.children),
                kept=len(screened.children), before=len(baseline.credited),
                after=len(filtered.credited), peak=len(peak), area=len(area),
                peak_sse=float(sum(error[peak])), area_sse=float(sum(error[area])))


def run():
    paired, summary = {}, {}
    for kind in ("gaussian", "ring", "overlap", "late", "stable", "after_probes"):
        start, n = (13100, 24) if kind in ("overlap", "late") else (13200, 16)
        rows = [trial(i, kind) for i in range(start, start+n)]
        paired[kind] = rows
        totals = {k: sum(row[k] for row in rows) for k in rows[0] if k != "seed"}
        for k in ("peak", "area"):
            totals[k+"_rms"] = (float(np.sqrt(totals[k+"_sse"]/totals[k])) if totals[k] else None)
        summary[kind] = totals
    return dict(summary=summary, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
