"""Fixed evaluation panel and compact angular evidence. No native imports."""
import itertools

from tools.probes.frontier_geometry_contract import distance
from tools.probes.frontier_sparse_events import GROUPS, PANEL, VIEWS

SEEDS = (1885, 1886, 1887, 1888)
ARMS = ("stock", "query", "bound", "factor", "reversed")
FAMILIES = GROUPS + ("transfer_objects", "transfer_names", "red_objects", "red_names")
LAYERS = ("raw_prompt", "prepared_query", "decoder_query", "presented_mesh_input",
          "l5", "decoder_read")
SLOTS = ("identity", "clause", "value")
CELLS = tuple(f"{v}.{i}" for v in VIEWS for i in (0, 1))
EDGES = tuple(itertools.combinations(range(6), 2))


def panel():
    rows = list(PANEL)
    for group, entities, palette in (
        ("transfer_objects", ("compass", "mirror"), ("white", "black")),
        ("transfer_names", ("Alice", "Alicia"), ("white", "black")),
        ("red_objects", ("compass", "mirror"), ("red", "white")),
        ("red_names", ("Alice", "Alicia"), ("red", "black")),
    ):
        for v in VIEWS:
            colors = palette[::-1] if v == "swap" else palette
            names = group.endswith("names")
            facts = [f"{e} is wearing {c}" if names else f"the {e} is painted {c}"
                     for e, c in zip(entities, colors, strict=True)]
            body = " and ".join(facts[::-1] if v == "para" else facts)
            for i, e in enumerate(entities):
                question = f"What color is {e} wearing?" if names else f"What color is the {e}?"
                rows.append((f"{group}.{v}.{i}", body[0].upper()+body[1:]+". "+question, colors[i]))
    return tuple(rows)


CASES = panel()


def angular(rows):
    if len(rows) != 6:
        raise ValueError("need a complete family")
    return [distance(rows[i], rows[j]).cosine_distance for i, j in EDGES]
