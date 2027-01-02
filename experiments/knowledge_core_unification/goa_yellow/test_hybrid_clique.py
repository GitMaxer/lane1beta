"""Independent exact cardinality oracle and budget/receipt controls."""
from itertools import combinations
from dataclasses import replace
import random
import unittest

try:
    from .operators import CompatibilityGraph
    from .hybrid_clique import POLICIES, hybrid_max_clique, verify_hybrid_result
except ImportError:
    from operators import CompatibilityGraph
    from hybrid_clique import POLICIES, hybrid_max_clique, verify_hybrid_result


def fixture(n, states):
    ids = tuple(f"v{i}" for i in range(n))
    pairs = tuple(combinations(ids,2))
    edges = [e for e,s in zip(pairs,states) if s == 1]
    forbidden = [e for e,s in zip(pairs,states) if s == 2]
    graph = CompatibilityGraph.from_edges(ids,edges,forbidden)
    return graph,{frozenset(e) for e in edges}


def oracle(ids,edges):
    for k in range(len(ids),-1,-1):
        for subset in combinations(ids,k):
            if all(frozenset(p) in edges for p in combinations(subset,2)):
                return k
    raise AssertionError


def check(graph,edges,expected,budget,policy):
    result = hybrid_max_clique(graph,budget,policy=policy)
    assert verify_hybrid_result(graph,result,budget=budget,policy=policy)
    assert result == hybrid_max_clique(graph,budget,policy=policy)
    assert all(frozenset(e) in edges for e in combinations(result.search.witness,2))
    assert len(result.search.witness) <= expected <= result.search.upper_bound
    assert result.search.work <= budget
    if result.search.complete:
        assert len(result.search.witness) == expected
        assert result.search.upper_bound == expected
    return result


class TestHybridClique(unittest.TestCase):
    def test_exhaustive(self):
        for n in range(6):
            m = n*(n-1)//2
            for mask in range(1<<m):
                graph,edges = fixture(n,[(mask>>i)&1 for i in range(m)])
                expected = oracle(graph.ids,edges)
                for policy in POLICIES:
                    result = check(graph,edges,expected,100000,policy)
                    assert result.search.complete

    def test_random_conflicts_and_budget_sweeps(self):
        rng = random.Random(620270102)
        for n in (6,8,10,12):
            for _ in range(8):
                graph,edges = fixture(n,[rng.randrange(3) for _ in range(n*(n-1)//2)])
                expected = oracle(graph.ids,edges)
                for budget in (0,1,16,64,256,1024,1000000):
                    for policy in POLICIES:
                        result = check(graph,edges,expected,budget,policy)
                        if budget == 1000000:
                            assert result.search.complete

    def test_policy_decisions_and_true_dynamic_choice(self):
        # A dense deterministic graph; at least one route threshold is
        # active. Search receipt contains actual color and size calls only.
        rng = random.Random(1201)
        graph,edges = fixture(16,[int(rng.random()<.70) for _ in range(16*15//2)])
        expected = oracle(graph.ids,edges)
        for policy in POLICIES:
            result = check(graph,edges,expected,1000000,policy)
            assert result.search.complete
            if policy == "always_color":
                assert result.color_calls > 0 and result.size_calls == 0
            elif policy == "never_color":
                assert result.size_calls > 0 and result.color_calls == 0
        # This specific independently generated fixture exercises both
        # choices at different recursion nodes under fixed policy A.
        result = hybrid_max_clique(graph,1000000,policy="A")
        assert result.color_calls > 0 and result.size_calls > 0

    def test_invalid_budget_policy_and_tamper(self):
        graph,edges = fixture(3,[1,1,0])
        for bad in (-1,True,1.3,"10"):
            with self.assertRaises(ValueError):
                hybrid_max_clique(graph,bad)
        with self.assertRaises(ValueError):
            hybrid_max_clique(graph,10,policy="unknown")
        result = hybrid_max_clique(graph,100000,policy="A")
        for changed in (
            replace(result,policy="B"),
            replace(result,nodes=-1),
            replace(result,color_calls=result.nodes+1),
            replace(result,route_work=result.search.work+1),
            replace(result,search=replace(result.search,epistemic_kind="fact")),
            replace(result,search=replace(result.search,witness=("v1","v2"))),
        ):
            assert not verify_hybrid_result(graph,changed,budget=100000,policy="A")


if __name__ == "__main__":
    unittest.main()
