from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import unittest
import numpy as np
from hkb import (Chart, Fact, Law, Map, Role, Journal, LocalFrame, alternatives,
                 diagnose, discover, inspect, qualified_read, read)
from hkb.__main__ import run
from hkb.geometry import anchor
from experiments.worlds import generate, ROLES
from experiments.benchmark import learn
from experiments.challenge import supplier

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = json.loads((ROOT / "examples/chess.json").read_text(encoding="utf-8"))
W = Map.load(BUNDLE["map"])
RULE = Law.load(BUNDLE["laws"][0])


class ScopeTests(unittest.TestCase):
    def test_chess(self):
        rows = run(BUNDLE)["results"]
        self.assertEqual([r["status"] for r in rows],
                         ["inferred", "supported", "collision", "unknown"])
        self.assertEqual([r["values"] for r in rows], [("медь",), ("дерево",), (), ()])
        self.assertEqual(rows[1]["geometry"]["accepted"], "дерево")
        self.assertIsNone(rows[2]["geometry"]["accepted"])

    def test_external_only(self):
        for origin in ("inferred", "model", "candidate"):
            with self.assertRaises(ValueError):
                replace(W.facts[0], origin=origin)

    def test_duplicate_replace_and_typing(self):
        with self.assertRaises(ValueError):
            W.revise(add=W.facts[:1])
        with self.assertRaises(ValueError):
            W.revise(add=[replace(W.facts[0], key="new", obj="медь")])
        with self.assertRaises(KeyError):
            W.revise(retract=["missing"])

    def test_snapshot(self):
        self.assertEqual(Map.load(W.dump()).version, W.version)
        reverse = Map(W.entities, W.roles[::-1], W.facts[::-1])
        self.assertEqual(W.version, reverse.version)
        with self.assertRaises(TypeError):
            W.entities["new"] = "object"
        self.assertNotEqual(W.revise(retract=["A1"]).version, W.version)

    def test_law_schema(self):
        with self.assertRaises(ValueError):
            replace(RULE, path=(RULE.head,))
        with self.assertRaises(ValueError):
            inspect(W, replace(RULE, path=RULE.path[::-1]), "А", "конь")
        with self.assertRaises(ValueError):
            Law.load(dict(key="k", path="ab", head="h"))
        with self.assertRaises(ValueError):
            inspect(W, replace(RULE, guard=("состав", "медь")), "А", "конь")

    def test_source_regression(self):
        for key in ("B1", "B2"):
            f = replace(W.records["B3"], source=W.records[key].source)
            changed = W.revise(retract=["B3"], add=[f])
            ans = read(changed, [RULE], "Б", "конь")
            self.assertEqual(ans.status, "dependent_match")
            self.assertFalse(ans.traces[0].independent)

    def test_learning_sources_cannot_confirm(self):
        for k in ("B1", "B3"):
            rule = replace(RULE, sources=(W.records[k].source,))
            self.assertEqual(read(W, [rule], "Б", "конь").status, "dependent_match")

    def test_dependent_mismatch(self):
        rule = replace(RULE, sources=("опись",))
        result = read(W, [rule], "В", "конь")
        self.assertEqual(result.status, "dependent_mismatch")
        self.assertEqual(result.values, ())
        self.assertFalse(diagnose(result.traces).alternatives)

    def test_missing_path(self):
        world = W.revise(retract=["B2"])
        self.assertEqual(read(world, [RULE], "Б", "конь").status, "unknown")

    def test_multiple_independent_witnesses(self):
        f = replace(W.records["B3"], key="repeated", source="игрок")
        self.assertEqual(read(W.revise(add=[f]), [RULE], "Б", "конь").status, "supported")

    def test_conflicting_head_and_premise(self):
        for k in ("B2", "B3"):
            changed = W.revise(add=[replace(W.records[k], key="bad", obj="медь")])
            self.assertEqual(read(changed, [RULE], "Б", "конь").status, "map_conflict")

    def test_membership_is_open(self):
        role = tuple(replace(r, functional=False) if r.name == RULE.head else r for r in W.roles)
        s = Map(W.entities, role, W.facts)
        self.assertEqual(read(s, [RULE], "В", "конь").status, "inferred")

    def test_set_paths_and_budget(self):
        roles = tuple(replace(r, functional=False) for r in W.roles)
        s = Map(W.entities, roles, W.facts)
        s = s.revise(add=[replace(W.records["A2"], obj="дерево", key="A3")])
        self.assertEqual(len(read(s, [RULE], "А", "конь").values), 2)
        self.assertEqual(read(s, [RULE], "А", "конь", budget=1).status, "deferred")
        t = Map(s.entities, tuple(replace(r, functional=r.name == RULE.head) for r in roles), s.facts)
        self.assertEqual(read(t, [RULE], "А", "конь").status, "path_conflict")

    def test_two_laws(self):
        s = W
        s = Map(s.entities, s.roles + (Role("other", "предмет", "материал"),),
                s.facts + (Fact("new", "А", "монета", "other", "дерево", "inspector"),))
        second = replace(RULE, key="alternative", path=("замена", "other"))
        result = read(s, [RULE, second], "А", "конь")
        self.assertEqual(result.status, "law_conflict")
        self.assertFalse(result.values)

    def test_replay_and_journal(self):
        j = Journal()
        a = j.review(W, [RULE], "В", "конь")
        newer = W.revise(retract=["C3"])
        b = j.replay(a.key, newer)
        self.assertEqual(a.answer.status, "collision")
        self.assertEqual(b.answer.status, "inferred")
        self.assertEqual(a.key, b.previous)
        self.assertEqual(j.replay(b.key, W).answer, a.answer)
        snapshots = {w.version: w for w in (W, newer)}
        self.assertEqual(Journal.restore(j.jsonl(), snapshots).events, j.events)
        with self.assertRaises(ValueError):
            Journal.restore(j.jsonl().replace("collision", "supported"), snapshots)
        with self.assertRaises(ValueError):
            j.review(W, [RULE], "Б", "конь", previous=a.key)

    def test_diagnose(self):
        t = inspect(W, RULE, "В", "конь")
        self.assertEqual(len(diagnose(t, include_sources=False).alternatives), 4)
        self.assertEqual(len(diagnose(t).alternatives), 7)
        self.assertTrue(diagnose(t, budget=1).truncated)
        self.assertFalse(diagnose(t, budget=1).alternatives)
        with self.assertRaises(ValueError):
            diagnose(t + inspect(W.revise(retract=["B1"]), RULE, "В", "конь"))

    def test_bounded_diagnosis_against_exhaustive(self):
        t, = inspect(W, RULE, "В", "конь")
        other = replace(t, law=replace(RULE, key="p"),
                        observed=(replace(t.observed[0], key="alt"),))
        rows = [t, other]
        sets = [{"law:" + r.law.key} | {"fact:" + k for k in r.dependencies} for r in rows]
        choices = sorted(set.union(*sets))
        expect = []
        for n in (1, 2):
            for option in combinations(choices, n):
                if all(set(option) & s for s in sets) and not any(set(x) < set(option) for x in expect):
                    expect.append(option)
        self.assertEqual(diagnose(rows, max_faults=2, include_sources=False).alternatives,
                         tuple(sorted(expect)))

    def test_common_source(self):
        self.assertEqual(len(supplier(1799)["with_sources"]["alternatives"]), 2)


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = generate(1000, 1701)
        cls.world = cls.split.visible
        cls.laws = [item.law for item in learn(cls.split, 1701)]
        cls.charts = [Chart(cls.world, scope, names, ROLES, seed=1701)
                      for scope, names in cls.split.vocab.items()]
        cls.chart = cls.charts[2]
        cls.first = cls.split.hidden[0]

    def test_hidden_not_in_inputs(self):
        self.assertEqual(len(self.split.hidden), 100)
        self.assertNotIn("h", self.chart.ops)
        for f in self.split.hidden:
            self.assertFalse(self.world.lookup(f.scope, f.subject, "h"))

    def test_context_discovery(self):
        self.assertEqual([law.path for law in self.laws], [("a","b"), ("b","a")])
        self.assertTrue(all(law.sources for law in self.laws))

    def test_guard_clash(self):
        x = self.first.subject
        f = self.world.records[x + "-mode"]
        altered = self.world.revise(add=[replace(f, key="added", obj="night" if f.obj == "day" else "day")])
        self.assertEqual(read(altered, self.laws, f.scope, x).status, "map_conflict")
        missing = self.world.revise(retract=[f.key])
        self.assertEqual(read(missing, self.laws, f.scope, x).status, "unknown")

    def test_reject_leaky_candidates(self):
        for second, roles in ((0, ROLES), (1, ("h","a"))):
            with self.assertRaises(ValueError):
                discover(self.world, self.charts[0], self.charts[second],
                         head="h", guard=("mode", "day"), candidates=roles)

    def test_independent_veto(self):
        scope = self.charts[1].scope
        f = next(f for f in self.world.facts if f.role == "h" and f.scope == scope and
                 self.world.lookup(f.scope, f.subject, "mode")[0].obj == "day")
        value = next(x for x in self.charts[1].names if x != f.obj)
        altered = self.world.revise(retract=[f.key], add=[replace(f, obj=value)])
        a, b = [Chart(altered, c.scope, c.names, ROLES, seed=1701) for c in self.charts[:2]]
        result = discover(altered, a, b, head="h", guard=("mode", "day"), candidates=ROLES)
        self.assertEqual(result.status, "veto")
        self.assertIsNone(result.law)

    def test_anchor_continuity(self):
        np.testing.assert_array_equal(anchor(self.first.subject, 128, 1701),
                                      self.chart.encode([self.first.subject])[0])

    def test_continuous_composition(self):
        x = self.chart.encode(self.chart.names)
        for path in (("a", "b", "d"), ("b", "a", "d", "b")):
            truth = list(self.chart.names)
            for role in path:
                truth = [self.world.lookup(self.chart.scope, k, role)[0].obj for k in truth]
            np.testing.assert_allclose(self.chart.follow(x, path), self.chart.encode(truth), atol=1e-10)

    def test_fail_closed(self):
        for state in (np.zeros((1,128)), -self.chart.encode([self.first.subject])):
            out = qualified_read(self.world, self.chart, self.laws, self.first.subject, state)
            self.assertEqual(out.status, "geometry_disagrees")
            self.assertIsNone(out.value)
        with self.assertRaises(ValueError):
            qualified_read(self.world, self.chart, self.laws, self.first.subject, np.full((1,128), np.nan))

    def test_law_invalidation(self):
        fit_record = next(f for f in self.world.facts if f.scope == self.charts[0].scope)
        updated = self.world.revise(retract=[fit_record.key])
        query = self.first.scope, self.first.subject
        self.assertEqual(read(updated, self.laws, *query).status, "stale_law")
        self.assertEqual(read(updated.revise(add=[fit_record]), self.laws, *query).status,
                         "inferred")
        from dataclasses import asdict
        encoded = json.loads(json.dumps(asdict(self.laws[0])))
        self.assertEqual(self.laws[0], Law.load(encoded))

    def test_invalidation(self):
        old = self.world
        new = old.revise(add=[self.first])
        with self.assertRaises(ValueError):
            qualified_read(new, self.chart, self.laws, self.first.subject)
        self.assertEqual(qualified_read(old, self.chart, self.laws, self.first.subject).value,
                         self.first.obj)

    def test_rank_and_local_closure(self):
        op = self.chart.ops["a"]
        self.assertEqual(op.rank, 50)
        x = self.chart.codes[:5]
        small = LocalFrame.around(x)
        expanded = small.expand(op)
        self.assertGreater(small.step(op, x @ small.q)[1].mean(), 0.1)
        self.assertLess(expanded.step(op, x @ expanded.q)[1].max(), 1e-10)

    def test_distributions(self):
        s = self.first.subject
        o = next(f.subject for f in self.split.hidden if f.obj != self.first.obj and f.scope == self.first.scope)
        result = alternatives(self.world, self.chart, self.laws, [(s,.2),(o,.8)])
        self.assertEqual(result.status, "ambiguous")
        self.assertEqual(dict(result.distribution)[self.first.obj], .2)
        self.assertIsNone(result.value)
        for mass in (0, .9, float("nan")):
            with self.assertRaises(ValueError):
                alternatives(self.world, self.chart, self.laws, [(s,mass)])

    def test_ambiguity_vocabulary_limit(self):
        s = self.first.subject
        altered = self.world.revise(retract=[s+"-mode"])
        chart = Chart(altered, self.chart.scope, self.chart.names, ROLES)
        result = alternatives(altered, chart, self.laws, [(s,.1),(self.chart.names[1],.9)])
        self.assertEqual(result.status, "unresolved")
        self.assertFalse(result.distribution)


if __name__ == "__main__":
    unittest.main()
