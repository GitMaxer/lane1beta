"""One early explanation, a refuting measurement and a versioned prediction."""
import json
from hkb import Source, explore_validity
from .frontier import World


def demo(seed=12000):
    w = World(seed, "weak")

    def read(i):
        return w.truth(w.menu[[i]])[0]+w.noise[i]

    p = explore_validity(w.opening, w.menu, Source("probes"), read)
    revised = p.verify(w.witness(1, False), w.witness(2, True))
    context = dict(units=w.opening.units, mode=w.opening.mode)
    i, delta = p.surprises[0]
    point = w.menu[i]
    return dict(original=vars(p.original), accepted_candidate=vars(p.candidate),
                measured=dict(index=i, point=point.tolist(), predicted=p.original.predict([point])[0],
                              observed=p.extra.outputs[p.indices.index(i)], signed_error=delta),
                conflicts=len(p.surprises), requests=len(p.indices),
                reading=revised.explain(point, **context),
                after_withdrawal=revised.explain(point, withdrawn=("probes",), **context),
                center=revised.explain([.2, .4], withdrawn=("probes",), **context))


if __name__ == "__main__":
    print(json.dumps(demo(), allow_nan=False, indent=2))
