"""Cross-check every returned field except the number of decoded pages."""

import unittest
from dataclasses import replace

import numpy as np
from experiments.knowledge_core_unification.hkb.adaptive import (
    AdaptiveIndex,
    _allocate,
    _gain,
    _lookup,
    _pack,
    _split,
)
from experiments.knowledge_core_unification.hkb.adaptive_benchmark import (
    ARGS,
    observe,
    population,
)
from experiments.knowledge_core_unification.hkb.bound_world import HOME, record, world
from experiments.knowledge_core_unification.hkb.content_bound import bounded_search
from experiments.knowledge_core_unification.hkb.content_scalar import SearchGeometry
from experiments.knowledge_core_unification.hkb.content_search import distance, search
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from experiments.knowledge_core_unification.hkb.superposition import Memory


class AdaptiveTests(unittest.TestCase):
    def compare(self, idx, cue, *args, dual=False, **policy):
        s = idx.seal
        expected = search(s.memory, *(args or ARGS), cue, **policy)
        bounded = bounded_search(
            s,
            *(args or ARGS),
            cue,
            index=idx,
            geometry=SearchGeometry(s) if dual else None,
            **policy,
        )
        self.assertEqual(
            replace(bounded.result, decoded_pages=expected.decoded_pages), expected
        )
        self.assertFalse(bounded.result.execution_permitted)
        return bounded

    def test_cells_never_exceed_exact_score(self):
        # Exhaust all 42 layouts, including zero-bit axes and ordinal endpoints.
        rng = np.random.default_rng(9803)
        rows = [
            (63, j, tuple(map(float, p)))
            for j, p in enumerate(rng.dirichlet([0.15] * 3, 64))
        ]
        rows += [
            (63, 0, (1.0, 0.0, 0.0)),
            (63, 63, (0.0, 0.0, 1.0)),
            (63, 32, (0.0, 1.0, 0.0)),
            (63, 31, (0.5, 0.0, 0.5)),
        ]
        for w in (0.0, 0.5, 1.0):
            for query in rows[-4:]:
                cue = Field((query,))
                exact = [distance(cue, Field((r,)), w)[0] for r in rows]
                for c in range(7):
                    for a in range(9 - c):
                        layout = (a << 4) | (8 - c - a)
                        lut = _lookup(layout, *query[1:], w)
                        self.assertEqual(len(lut), 256)
                        for row, score in zip(rows, exact, strict=True):
                            self.assertLessEqual(lut[_pack(layout, row)], score + 1e-12)

    def test_learning_matches_pairwise_objective(self):
        points = [(0.0, 0.5, l / 63) for l in range(64)]
        self.assertEqual(_split(_allocate(points)), (1, 1, 6))
        self.assertEqual(_split(_allocate([(0.5, 0.4, 6 / 63)] * 20)), (3, 3, 2))
        v = np.array([0.0, 0.1, 0.1, 0.25, 0.7499, 1.0])
        for bits, g in enumerate(_gain(v, 8)):
            k = 1 << bits
            start = np.minimum(k - 1, np.floor(k * v))[:, None] / k
            costs = (
                np.maximum(0.0, np.maximum(start - v, v - start - 1 / k) - 1e-4) ** 2
            )
            self.assertAlmostEqual(g, float(costs.mean()), places=12)

    def test_scope_sparse_partial_and_cutoffs(self):
        w = world(9811, 64)
        for width in (256, 512):
            m = Memory.acquire(w.body, ("sense",), width=width)
            s = SealedMemory(m)
            idx = AdaptiveIndex(s)
            self.assertEqual(sum(map(len, idx.blocks)), 256)
            page = m.pages[-1]
            cue = page.unbind(m.seed)[page.slots[-1].key]
            self.assertGreater(self.compare(idx, cue, top_k=1).pruned_pages, 0)
            for x in (idx, AdaptiveIndex(s, False)):
                for kw in (
                    {"level_weight": 0.0},
                    {"level_weight": 1.0},
                    {"max_pages": 1},
                    {"min_margin": 1.0},
                    {"min_coverage": 1.0},
                    {"top_k": 16},
                ):
                    self.compare(x, cue, **kw)
                self.compare(x, Field(cue.rows[1:]), dual=True, top_k=1)
                self.compare(x, Field(()))
                self.compare(x, Field(((63, 1, (0.0, 0.0, 1.0)),)))
                self.compare(x, cue, ("elsewhere", *HOME[1:]), *ARGS[1:])
                self.compare(x, cue, HOME, "sense", "patient", "agent")
                self.compare(x, cue, HOME, "absent", "agent", "patient")
                remote = Field(tuple((i, 63 - l, p) for i, l, p in cue.rows))
                self.assertEqual(
                    self.compare(x, remote, max_score=0.0).result.status,
                    "distance_abstain",
                )

    def test_ties_across_pages_stale_and_revoke(self):
        w = world(9829, 47, reserved=("zz",))
        who = "held-0"
        pins = record(w.body, "dup", "zz", w.states[who])
        m = Memory.acquire(w.body, ("sense",))
        idx = AdaptiveIndex(SealedMemory(m))
        page = m.pages[0]
        cue = page.unbind(m.seed)[(*HOME, "sense", "agent", who, "patient")]
        tied = self.compare(idx, cue, top_k=1)
        self.assertEqual(tied.result.status, "ambiguous")
        self.assertGreaterEqual(tied.result.tied, 2)
        w.body.revoke(pins[0])
        self.assertEqual(self.compare(idx, cue).result.status, "stale")
        seal = idx.seal.reseal(m.refresh())
        with self.assertRaises(ValueError):
            bounded_search(seal, *ARGS, cue, index=idx)
        new = idx.reseal_copy(seal)
        hits = self.compare(new, cue, top_k=16).result.hits
        self.assertNotIn("zz", [h.address[5] for h in hits])

    def test_reuse_and_refit_after_drift(self):
        b, probes, who = population(9803, "common", 96)
        idx = AdaptiveIndex(SealedMemory(Memory.acquire(b, ("sense",))))
        count = len(idx.seal.memory.pages)
        self.assertEqual(count, 8)
        cue = probes[0][1]
        for rev in (1, 2):
            new = Field(tuple((i, l + rev, p) for i, l, p in cue.rows))
            observe(b, who, new, rev)
            seal = idx.seal.reseal(idx.seal.memory.refresh())
            idx = idx.reseal_copy(seal)
            self.assertEqual(idx.refitted, rev == 2)
            self.assertEqual(idx.reused_pages, 7 if rev == 1 else 0)
            if rev == 2:
                self.assertEqual(idx.blocks, AdaptiveIndex(seal).blocks)
            self.compare(idx, new, top_k=1)
        other = SealedMemory(Memory.acquire(b, ("sense",), seed=1))
        self.assertEqual(idx.reseal_copy(other).reused_pages, 0)

    def test_bad_blocks_and_layout_fail_closed(self):
        b, cues, _ = population(9803, "levels", 24)
        s = SealedMemory(Memory.acquire(b, ("sense",)))
        cue = cues[0][1]
        for attr, bad in (("layout", bytes(64)), ("blocks", (b"",)), ("_pin", b"")):
            idx = AdaptiveIndex(s)
            object.__setattr__(idx, attr, bad)
            result = bounded_search(s, *ARGS, cue, index=idx).result
            self.assertEqual(result.status, "interference")
            self.assertIsNone(result.candidate)
            rebuilt = idx.reseal_copy(s)
            self.assertTrue(rebuilt.intact())
            self.assertEqual(rebuilt.reused_pages, 0)
            self.compare(rebuilt, cue)

    def test_suggest_excludes_missing_partial_and_stale_sets(self):
        w = world(9851, 2)
        shared = (1.0, 0.0, 0.0)
        records = []
        for j in (0, 1):
            state = {0: shared, 9: shared, 63: (0.0, float(j), float(1 - j))}
            if j:
                state[7] = shared
            who = "held-" + str(j)
            records += record(w.body, "obs-" + who, who, state, revision=1)
        m = Memory.acquire(w.body, ("sense",))
        index = AdaptiveIndex(SealedMemory(m))
        cue = Field(((0, 1, shared),))
        available = (1 << 7) | (1 << 9) | (1 << 63)
        r = self.compare(index, cue).result
        self.assertEqual(r.status, "ambiguous")
        self.assertEqual(index.suggest(r, available, 0.5), 63)
        self.assertIsNone(index.suggest(r, available, 1.0))
        self.assertIsNone(index.suggest(r, (1 << 9) | (1 << 7), 0.5))
        short = self.compare(index, cue, top_k=1).result
        self.assertIsNone(index.suggest(short, available, 0.5))
        self.assertIsNone(index.suggest(replace(r, generation="other"), available, 0.5))
        w.body.revoke(records[0])
        self.assertIsNone(index.suggest(r, available, 0.5))

    def test_pinned_native_measurements_do_not_invent_unique_identity(self):
        # Reuse Wave 15A's hash-checked measurement codec. The two sources
        # are the same archive the body saw, not a held-out text test.
        from experiments.knowledge_core_unification.global_merge import (
            archive_m_acquisition as archive,
        )
        from experiments.knowledge_core_unification.hkb.body import (
            KnowledgeBody,
            ParameterSpec,
        )
        from experiments.knowledge_core_unification.hkb.contract import LABELS

        docs = archive.source_docs()
        cases = tuple(docs[8311]["after_B"])
        body = KnowledgeBody(
            "archive-search",
            [*cases, "measurement"],
            {"sense": ("agent", "patient")},
            parameters=(ParameterSpec("decision_count", "int64", "count", 0, 63),),
        )
        cues = []
        for seed in archive.FILES:
            for case in cases:
                phase = "after_A" if case in docs[seed]["after_A"] else "after_B"
                body.write(archive.packet(docs, seed, case, phase))
                state, levels = archive.measured(docs[seed][phase][case])
                cues.append(
                    Field(
                        tuple((i, levels[LABELS[i]], state[i]) for i in archive.SLOTS)
                    )
                )
        self.assertEqual(len(cues), 20)
        for width in (256, 512):
            m = Memory.acquire(body, ("sense",), width=width, seed=9421)
            idx = AdaptiveIndex(SealedMemory(m))
            for cue in cues:
                exact = self.compare(idx, cue, top_k=16).result
                self.assertEqual(exact.status, "ambiguous")
                self.assertIsNone(exact.candidate)
                self.assertIsNone(idx.suggest(exact, ((1 << 64) - 1) ^ cue.mask, 0.5))
