"""One recorded collision, one conditional law and a terminal witness."""
import json
from hkb import discover_children, screen_transfer
from .worlds import World


def example(seed=13100, kind="opposite"):
    w = World(seed, kind)
    archive = w.archive()
    family = discover_children(archive, mode="flexible")
    decision = family.audit(w.block(1), w.block(2))
    menu = w.block(3).sample
    applied = screen_transfer(decision, menu.inputs, menu.source, menu.outputs.__getitem__)
    test = w.block(4)
    final = applied.transfer(test)
    return applied, test, final


def run():
    applied, _, final = example()
    events = applied.family.archive.events
    e = max((r for r in events if r.index in final.credited), key=lambda r: abs(r.delta))
    trace = applied.explain(e.index)
    terminal = dict(final.checks)[trace["child"]]
    return dict(counts=dict(collisions=len(events), groups=len(applied.family.groups),
                            children=len(applied.children), credited=len(final.credited)),
                trace=trace, transfer=vars(terminal),
                withdrawal=applied.explain(e.index, withdrawn=("a",))["status"])


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
