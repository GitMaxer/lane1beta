"""Expose audited feedback equations in HKB while keeping U18 in charge of execution."""
import json
from hkb.core import digest
from hkb.feedback import TOLERANCE, inputs
from hkb.witness import Unresolved


def index(builder, habitat, key):
    edition = habitat.active(key)
    model = edition.model
    setup = model.setup
    namespace = "circuit/"+digest(vars(setup))
    nodes = tuple(builder.register(namespace, name, "switch") for name in setup.switches)
    parents = [("ancestor", index(builder, habitat, k)) for k in model.parents]
    laws = []
    for j, op in enumerate(model.network.operators):
        parts = [("output", nodes[j])]
        parts.extend((f"argument{k}", nodes[inputs(j)[k]]) for k in op.parents)
        record = builder.bind("equation", parts, [key, j, vars(op)], edition.origin.groups)
        laws.append(("member", record))
    return builder.bind("feedback", [*parents, *laws],
                        [key, vars(setup), TOLERANCE, edition.errors], edition.origin.groups)


def predict(graph, habitat, handle, rows, state, *, initial=None):
    if not graph.active(handle) or graph.rows[handle].kind != "feedback":
        raise Unresolved("inactive network")
    if state.budget < 3 or len(state.gains) != 3:
        raise Unresolved("missing roles")
    key = json.loads(graph.rows[handle].payload)[0]
    # The source of authority may have been retired since the snapshot was made.
    active = habitat.active(key)
    if active.key != key or not active.passed:
        raise Unresolved("invalid version")
    values = habitat.forecast(key, rows, initial=initial)
    habitat.active(key)
    return values
