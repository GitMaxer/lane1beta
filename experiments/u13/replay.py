"""Known local defects from U12, excluded from the yield estimate."""
import json
from hkb.offspring import Archive, Evidence, discover_children
from hkb.refutation import explore
from hkb.validity import Sample
from hkb.witness import Source
from ..u12.frontier import World


def trial(seed):
    w = World(seed, "local")
    proposal = explore(w.opening, w.menu, Source("unused"), lambda i: None, cap=0)
    parent, = proposal.verify(w.witness(1, False)).regions
    base = Sample.read(Source("menu"), w.menu, w.truth(w.menu)+w.noise)
    dense = w.sample("dense", w.positions(1024, 2))
    plans = {}
    for kind, samples in (("menu", base), ("dense", dense)):
        archive = Archive(parent, Evidence(samples))
        plans[kind] = discover_children(archive, mode="signed")
    a, b = [Evidence(w.sample(name, w.positions(1024, 2))) for name in ("A", "B")]
    verdicts = {k: p.audit(a, b) for k, p in plans.items()}
    final = Evidence(w.sample("new", w.positions(1024, 2)))
    out = {}
    for k, d in verdicts.items():
        t = d.transfer(final)
        out[k] = dict(events=len(d.family.archive.events), groups=len(d.family.groups),
                      confirmed=sum(s.state == "passed" for _, s in t.checks),
                      credited=len(t.credited), rms=t.performance.rms_after)
    return out


def run():
    paired = [trial(seed) for seed in range(12000, 12020)]
    summary = {k: {m: sum(r[k][m] for r in paired) for m in
                   ("events", "groups", "confirmed", "credited")} for k in ("menu", "dense")}
    return dict(paired=paired, summary=summary)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
