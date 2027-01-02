"""One complete U18 episode through the new graph, including both withdrawal paths."""
import json
import numpy as np
from hkb import TheoryHabitat
from hkb.connectome import Builder
from hkb.temporal import rms
from hkb.witness import Unresolved
from goa.atlas import State
from goa.habitat import index, predict
from experiments.u18.study import research
from experiments.u18.worlds import Circuit


def run():
    lab, book = Circuit(18000, "coupled"), TheoryHabitat()
    log, edition = research(lab, book=book)
    if edition is None:
        raise AssertionError(log)
    b = Builder()
    handle = index(b, book, edition.key)
    graph, state = b.freeze(), State(3)
    predicted = []
    for i, rows in enumerate(lab.test):
        initial = lab.initial if i == 2 else None
        values = predict(graph, book, handle, rows, state, initial=initial)
        np.testing.assert_array_equal(values, book.forecast(edition.key, rows, initial=initial))
        predicted.append(values)
    errors = [rms(x-y) for x, y in zip(predicted, lab.reveal(), strict=True)]
    source = sorted(edition.origin.groups)[0]
    def blocked(g):
        try:
            predict(g, book, handle, lab.test[0], state)
        except Unresolved:
            return True
        return False

    off = blocked(graph.without(source))
    book.withdraw(source)
    return dict(edition=edition.key, network=handle, edges=edition.model.network.edges,
                rows=list(map(len, lab.test)), rms=errors, graph_blocked=off,
                source_blocked=blocked(graph), exact_parity=True)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
