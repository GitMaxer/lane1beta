"""End-to-end UKC proof -> Wave 5 atlas observation -> HMCE classifier."""

import unittest

import numpy as np
from knowledge_core import KnowledgeCore
from test_knowledge_core import cue, row
from typed_atlas import (
    Atlas,
    Category,
    CategorySpec,
    IdentityWitness,
    Owner,
    Parameter,
    ParameterSpec,
    Source,
    Span,
)
from typed_view import TypedKnowledgeView

from experiments.knowledge_core_unification.hmce import AtlasRouter, Profile


class AtlasTests(unittest.TestCase):
    def setUp(self):
        self.core = KnowledgeCore()
        self.owner = Owner("bridge")
        self.atlas = Atlas(
            self.owner,
            categories=(CategorySpec("topology"),),
            parameters=(
                ParameterSpec("confidence", "float64", "1", 0.0, 1.0),
                ParameterSpec("measure", "float64", "kg", 0.0, 10.0),
            ),
        )
        self.view = TypedKnowledgeView(self.core, self.atlas, self.owner)
        self.core.add_anchor("term", np.ones(64))
        self.anchors = []
        self.pins = []
        examples = []
        for i in range(4):
            value = f"sense{i}"
            hint = f"attribute{i}"
            self.core.add_anchor(value, np.eye(64)[i % 2])
            self.core.add_anchor(hint, np.eye(64)[i + 2])
            row(self.core, "s", f"o{i}", ("term", hint, value))
            examples.append((cue(self.core, "s", "attribute", hint),))
            anchor = self.atlas.mint(self.owner, value)
            self.anchors.append(anchor)
            pin = self.record(anchor, value, bool(i % 2))
            self.view.bind(value, anchor, pin)
            self.pins.append(pin)
        self.router = AtlasRouter(self.view, "s", "object", tuple(examples))
        self.cues = (cue(self.core, "s", "agent", "term"),)

    def record(self, a, name, present, low=1.0, high=1.0):
        raw = b"x hub trust mass"
        return self.atlas.register(
            self.owner,
            Source(
                name,
                0,
                name,
                raw,
                (IdentityWitness(a, Span(0, 1, b"x")),),
                (
                    Category(a, "topology", "hub", present, Span(2, 5, b"hub")),
                    Parameter(a, "confidence", "1", low, high, Span(6, 11, b"trust")),
                    Parameter(a, "measure", "kg", 2.0, 4.0, Span(12, 16, b"mass")),
                ),
            ),
        )

    def test_explicit_absence_and_immediate_revoke(self):
        pred = self.router.classify(np.eye(64)[1])
        self.assertGreater(dict(pred.categories)["hub"], 0.8)
        self.assertEqual(len(pred.categories), 1)
        route = self.router.query(self.cues, np.eye(64)[1], Profile({"hub": 1}))
        self.assertEqual(route.answer.status, "ambiguous")
        self.assertEqual(route.status, "clarify")
        self.atlas.revoke(self.owner, self.pins[1])
        with self.assertRaises(ValueError):
            self.router.classify(np.eye(64)[1])

    def test_conflict_and_recovery(self):
        pin = self.record(self.anchors[0], "conflict", True)
        with self.assertRaisesRegex(ValueError, "conflicting category"):
            self.router.query(self.cues, np.eye(64)[0])
        self.atlas.revoke(self.owner, pin)
        self.assertLess(
            dict(self.router.classify(np.eye(64)[0]).categories)["hub"], 0.2
        )
        self.record(self.anchors[0], "other", False, 0.1, 0.3)
        with self.assertRaisesRegex(ValueError, "conflicting parameter"):
            self.router.classify(np.eye(64)[0])

    def test_no_duplicate_fit_or_forged_view(self):
        with self.assertRaises(ValueError):
            AtlasRouter(self.view, "s", "object", self.router.examples * 2).classify(
                np.eye(64)[0]
            )
        with self.assertRaises(TypeError):
            AtlasRouter(object(), "s", "object", self.router.examples)
