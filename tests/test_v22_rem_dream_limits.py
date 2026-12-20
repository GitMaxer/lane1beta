from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago.organism_core import ZiwagoOrganism


class _Dreamer:
    def __init__(self):
        self.graphs = {}

    def register_graph(self, name, edges, node_types, provenance=None):
        self.graphs[name] = {"edges": edges, "node_types": node_types,
                             "provenance": provenance or {}}

    def match_graphs(self, source, target):
        return None


def test_rem_dream_applies_node_cap_to_nodes_not_edge_count():
    organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
    organism.world_graph = SimpleNamespace(edges=[
        SimpleNamespace(
            subject=f"subject-{index}",
            target=f"target-{index}",
            relation="related",
            source="family-a",
            status="asserted",
        )
        for index in range(10)
    ])
    organism.isomorphism_dreamer = _Dreamer()

    report = organism._rem_dream()

    graph = organism.isomorphism_dreamer.graphs["family-a"]
    assert len(graph["node_types"]) <= report["node_cap"] == 6
    assert len(graph["edges"]) == 3
    assert report["edges_skipped_by_node_cap"] == 7
    assert report["input_edges"] == report["eligible_edges"] == 10
    assert report["candidate_families"] == report["families_with_two_edges"] == 1
    assert report["graphs_registered"] == 1
    assert report["registered_graph_provenance"]["family-a"]["registered_edge_count"] == 3
    assert len(graph["provenance"]["edge_ledger"]) == 3


def test_rem_dream_provenance_tracks_source_edge_status_and_time():
    edges = [
        SimpleNamespace(subject="alpha", target="beta", relation="activates",
                        source="family-a|paper-1", status="asserted", edge_id="edge-1",
                        observed_at="2026-11-21T00:00:00Z"),
        SimpleNamespace(subject="gamma", target="delta", relation="supports",
                        source="family-a|paper-2", status="verified", edge_id="edge-2",
                        observed_at="2026-11-21T00:01:00Z"),
    ]
    organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
    organism.world_graph = SimpleNamespace(edges=edges)
    organism.isomorphism_dreamer = _Dreamer()

    report = organism._rem_dream()

    provenance = report["registered_graph_provenance"]["family-a"]
    assert provenance["source_count"] == 2
    assert {row["edge_id"] for row in provenance["edge_ledger"]} == {"edge-1", "edge-2"}
    assert {row["status"] for row in provenance["edge_ledger"]} == {"asserted", "verified"}


def test_rem_dream_reports_missing_graph_input_without_claiming_comparison():
    organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
    organism.world_graph = SimpleNamespace(edges=[])
    organism.isomorphism_dreamer = _Dreamer()
    organism.isomorphism_dreamer.graphs.update({"archived-a": {}, "archived-b": {}})

    report = organism._rem_dream()

    assert report["input_edges"] == 0
    assert report["eligible_edges"] == 0
    assert report["candidate_families"] == 0
    assert report["graphs_registered"] == 0
    assert report["pairs_compared"] == 0
    assert report["preexisting_dreamer_graphs"] == 2


def test_rem_dream_compares_graphs_when_two_eligible_families_exist():
    edges = []
    for family in ("family-a", "family-b"):
        edges.extend([
            SimpleNamespace(subject=f"{family}-s1", target=f"{family}-t1",
                            relation="activates", source=family, status="asserted"),
            SimpleNamespace(subject=f"{family}-s2", target=f"{family}-t2",
                            relation="supports", source=family, status="verified"),
        ])
    organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
    organism.world_graph = SimpleNamespace(edges=edges)
    organism.isomorphism_dreamer = _Dreamer()

    report = organism._rem_dream()

    assert report["input_edges"] == report["eligible_edges"] == 4
    assert report["families_with_two_edges"] == 2
    assert report["graphs_registered"] == 2
    assert report["pairs_compared"] == 1
