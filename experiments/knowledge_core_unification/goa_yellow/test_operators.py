"""Independent exhaustive set-based oracles, negative controls and limits."""
from itertools import combinations
from fractions import Fraction
import random

import unittest
from dataclasses import replace

try:
    from .operators import (CompatibilityGraph, max_clique, maximal_cliques,
                            max_kplex, max_quasiclique, verify_search_result,
                            verify_enumeration_result)
except ImportError:
    from operators import (CompatibilityGraph, max_clique, maximal_cliques,
                           max_kplex, max_quasiclique, verify_search_result,
                            verify_enumeration_result)


def fixture(n, edge_index, forbidden_index=()):
    ids = tuple(f"f{i}" for i in range(n))
    pairs = list(combinations(ids, 2))
    edges = [pairs[i] for i in edge_index]
    forbidden = [pairs[i] for i in forbidden_index]
    return (CompatibilityGraph.from_edges(ids, edges, forbidden),
            {frozenset(x) for x in edges}, {frozenset(x) for x in forbidden})


def subsets(ids):
    for size in range(len(ids)+1):
        for subset in combinations(ids, size):
            yield frozenset(subset)


def all_valid(ids, edges, forbidden, kind, value=None):
    """No production bit operations or ordering reused."""
    valid = []
    for subset in subsets(ids):
        pairs = tuple(frozenset(pair) for pair in combinations(subset, 2))
        if any(pair in forbidden for pair in pairs):
            continue
        degs = [sum(v in pair and pair in edges for pair in pairs) for v in subset]
        if kind == "clique":
            admitted = all(pair in edges for pair in pairs)
        elif kind == "kplex":
            admitted = all(len(subset)-1-d < value for d in degs)
        else:
            admitted = all(d >= value * (len(subset)-1) for d in degs)
        if admitted:
            valid.append(subset)
    return valid


def check_max(result, valid, edges, forbidden):
    witness = frozenset(result.witness)
    assert witness in valid
    assert len(result.witness) == len(witness)
    assert result.work <= result.budget
    assert all(frozenset(p) not in forbidden for p in combinations(witness, 2))
    assert {frozenset(p) for p in result.missing_pairs} == {
        frozenset(p) for p in combinations(witness, 2) if frozenset(p) not in edges
    }
    oracle = max(map(len, valid))
    assert len(witness) <= oracle <= result.upper_bound
    if result.complete:
        assert len(witness) == oracle == result.upper_bound
        assert result.certified_maximum
    else:
        assert not result.certified_maximum


def check_maximal(result, valid):
    got = tuple(frozenset(w) for w in result.witnesses)
    assert len(got) == len(set(got))
    assert result.work <= result.budget
    expected = {s for s in valid if not any(s < t for t in valid)}
    assert set(got) <= expected
    if result.complete:
        assert set(got) == expected


def _exhaustive(n):
    m = n * (n-1)//2
    for bitmask in range(1 << m):
        graph, edges, forbidden = fixture(n, (i for i in range(m) if bitmask >> i & 1))
        cliques = all_valid(graph.ids, edges, forbidden, "clique")
        for coloring in (False, True):
            result = max_clique(graph, 1000000, coloring=coloring)
            assert result.complete
            assert verify_search_result(graph, result, operator=result.operator, budget=1000000)
            check_max(result, cliques, edges, forbidden)
        for degeneracy in (False, True):
            for pivot in (False, True):
                result = maximal_cliques(graph, 1000000, degeneracy=degeneracy,
                                         pivoting=pivot)
                assert result.complete
                assert verify_enumeration_result(graph, result, budget=1000000, degeneracy=degeneracy,pivoting=pivot)
                check_maximal(result, cliques)
        for k in (1, 2, 3):
            result = max_kplex(graph, 1000000, k=k)
            assert result.complete and result.epistemic_kind == "hypothesis"
            assert verify_search_result(graph,result,operator="max_kplex",budget=1000000,k=k)
            check_max(result, all_valid(graph.ids, edges, forbidden, "kplex", k), edges, forbidden)
        for num, den in ((1, 2), (2, 3), (1, 1)):
            result = max_quasiclique(graph, 1000000, numerator=num, denominator=den)
            assert result.complete and result.epistemic_kind == "hypothesis"
            assert verify_search_result(graph,result,operator="max_quasiclique",budget=1000000,numerator=num,denominator=den)
            check_max(result, all_valid(graph.ids, edges, forbidden, "qc",
                                        Fraction(num, den)), edges, forbidden)


def _random_conflicts_and_budget_sweeps():
    rng = random.Random(20270102)
    for n in (6, 8, 10):
        for _ in range(10):
            m = n*(n-1)//2
            states = [rng.randrange(3) for _ in range(m)]
            graph, edges, forbidden = fixture(n, (i for i in range(m) if states[i] == 1),
                                              (i for i in range(m) if states[i] == 2))
            targets = ((lambda b: max_clique(graph, b), "clique", None),
                       (lambda b: max_clique(graph, b, coloring=False), "clique", None),
                       (lambda b: max_kplex(graph, b, k=3), "kplex", 3),
                       (lambda b: max_quasiclique(graph, b, numerator=3, denominator=4),
                        "qc", Fraction(3, 4)))
            for run, kind, value in targets:
                oracle = all_valid(graph.ids, edges, forbidden, kind, value)
                for budget in (0, 1, 8, 32, 128, 512, 10**7):
                    result = run(budget)
                    assert result == run(budget)
                    check_max(result, oracle, edges, forbidden)
                    if budget == 10**7:
                        assert result.complete
            cliques = all_valid(graph.ids, edges, forbidden, "clique")
            for budget in (0, 1, 32, 128, 512, 10**7):
                result = maximal_cliques(graph, budget)
                assert result == maximal_cliques(graph, budget)
                check_maximal(result, cliques)
                if budget == 10**7:
                    assert result.complete


def _nonhereditary_qc_and_hard_conflict():
    graph = CompatibilityGraph.from_edges(("a","b","c"), [("a","c"), ("b","c")])
    result = max_quasiclique(graph, 100000, numerator=1, denominator=2)
    assert result.witness == ("a","b","c")
    assert result.missing_pairs == (("a","b"),)
    graph = CompatibilityGraph.from_edges(("a","b","c"), [("a","c"), ("b","c")], [("a","b")])
    for result in (max_kplex(graph, 100000, k=3),
                   max_quasiclique(graph, 100000, numerator=1, denominator=2)):
        assert result.complete and len(result.witness) == 2
        assert result.epistemic_kind == "hypothesis"


def _output_limit_is_not_completion():
    graph, edges, forbidden = fixture(5, [])
    result = maximal_cliques(graph, 100000, output_limit=2)
    assert result.status == "output_limit"
    assert not result.complete and len(result.witnesses) == 2
    result = maximal_cliques(graph, 100000, output_limit=5)
    assert result.complete and len(result.witnesses) == 5


def _bad_budget(bad):
    graph, _, _ = fixture(2, [])
    for run in (max_clique, maximal_cliques, max_kplex, max_quasiclique):
        with unittest.TestCase().assertRaises(ValueError):
            run(graph, bad)


def _bad_graphs():
    for args in [
        (("a","a"), (0,0), (0,0)),
        (("a","b"), (2,0), (0,0)), # asymmetry
        (("a","b"), (2,1), (2,1)), # contradiction overlap
        (("a","b"), (1,0), (0,0)), # self
        (("a","b"), (4,0), (0,0)), # outside
        (("a","b"), (-1,0), (0,0)),
        (["a","b"], (0,0), (0,0)),
        (tuple(str(i) for i in range(513)), (0,)*513, (0,)*513),
    ]:
        with unittest.TestCase().assertRaises(ValueError):
            CompatibilityGraph(*args)
    with unittest.TestCase().assertRaises(ValueError):
        CompatibilityGraph.from_edges(("a","b"), [("a","z")])
    with unittest.TestCase().assertRaises(ValueError):
        CompatibilityGraph.from_edges(("a","b"), [("a","a")])
    with unittest.TestCase().assertRaises(ValueError):
        CompatibilityGraph.from_edges(("a","b"), [("a","b")]*3)


def _exactness_is_not_epistemic_proof():
    graph = CompatibilityGraph.from_edges(("a","b"), [("a","b")])
    for result in (max_kplex(graph, 100000, k=1),
                   max_quasiclique(graph, 100000, numerator=1, denominator=1)):
        assert result.certified_maximum
        assert result.epistemic_kind == "hypothesis"
        assert not result.missing_pairs
    assert max_clique(graph, 100000).epistemic_kind == "compatibility_witness"

def _tamper_verification():
    g = CompatibilityGraph.from_edges(("a","b","c","d"),
          [("a","c"),("b","c"),("c","d")],[("a","d")])
    r = max_kplex(g, 100000, k=2)
    assert verify_search_result(g,r,operator="max_kplex",budget=100000,k=2)
    for change in (
        {"operator":"max_clique_color"},
        {"epistemic_kind":"fact"},
        {"budget":100001},
        {"work":100001},
        {"work":True},
        {"witness":("a","d")},
        {"witness":("c","c")},
        {"witness":("b","a","c")},
        {"missing_pairs":()},
        {"upper_bound":g.size},
        {"status":"certified"},
    ):
        assert not verify_search_result(g,replace(r,**change),operator="max_kplex",
                                        budget=100000,k=2), change
    e = maximal_cliques(g,100000)
    assert verify_enumeration_result(g,e,budget=100000)
    for change in (
        {"witnesses":(("c",),)}, # nonmaximal
        {"witnesses":(("a","d"),)}, # incompatible
        {"witnesses":(e.witnesses[0], e.witnesses[0])},
        {"work":100001},
        {"status":"output_limit"},
    ):
        assert not verify_enumeration_result(g,replace(e,**change),budget=100000), change
    # Both verifiers explicitly cannot authenticate global completeness; they
    # validate local invariants. A separate oracle covers small graphs.


class TestOperators(unittest.TestCase):
    def test_exhaustive_graphs(self):
        for n in range(6):
            with self.subTest(n=n):
                _exhaustive(n)
    def test_random_conflicts_and_budgets(self):
        _random_conflicts_and_budget_sweeps()
    def test_qc_and_conflict(self):
        _nonhereditary_qc_and_hard_conflict()
    def test_output_limit(self):
        _output_limit_is_not_completion()
    def test_malformed_budgets(self):
        for value in (True,-1,3.2,"10"):
            with self.subTest(value=value):
                _bad_budget(value)
    def test_malformed_graphs(self):
        _bad_graphs()
    def test_tamper_verification(self):
        _tamper_verification()
    def test_epistemic_boundary(self):
        _exactness_is_not_epistemic_proof()

if __name__ == "__main__":
    unittest.main()
