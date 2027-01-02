"""Detached handoff tests; native lane tests use the stock module, no ticks."""
from dataclasses import replace
from hashlib import sha256
import struct
import unittest

try:
    from .goa_native import (SnapshotPin, FactPin, Request, ObservedLane, Readout,
                             NativeBinding, native_page_geometry, cue_bytes, LANE_BYTES)
except ImportError:  # standalone research test runner
    from goa_native import (SnapshotPin, FactPin, Request, ObservedLane, Readout,
                            NativeBinding, native_page_geometry, cue_bytes, LANE_BYTES)


def pin(i, *, source=None, subject=None, obj=None):
    return FactPin(f"f{i}", f"v{i}" if subject is None else subject, "rel",
                   f"v{i+1}" if obj is None else obj, "ctx", source or f"s{i}",
                   "gen1", 1, "observation", False, "v1")


def lane(f, kind="relation", tile=0, value=1., page=None):
    x = [0.] * 64
    x[tile] = value
    x[-1] = -0.
    raw = struct.pack("<64f", *x)
    return ObservedLane(f, page or f"page-{f.id}", 0, sha256(raw).hexdigest(),
                        "event", 1, kind, tile, .25, raw)


class FakeOwner:
    """Independent fixture verifier; real authority lives outside adapter."""
    def __init__(self):
        self.snap = SnapshotPin("owner", "gen1", "ctx", "v1")
        self.facts = {f.id: f for f in (pin(0), pin(1))}
        self.geometry = {f.id: (lane(f), lane(f, "context", 1, -2.))
                         for f in self.facts.values()}
        self.calls = []
        self.valid = True
        self.mutate_after = False
        self.expected_support = ("f0", "f1")
        self.expected_proof = "a" * 64

    def snapshot(self):
        self.calls.append("snapshot")
        return self.snap

    def fact(self, identity):
        self.calls.append(("fact", identity))
        return self.facts.get(identity)

    def verify_proof(self, request):
        self.calls.append("verify")
        return (self.valid is True and request.proof_key == self.expected_proof and
                tuple(f.id for f in request.support) == self.expected_support)

    def lanes(self, fact):
        self.calls.append(("lanes", fact.id))
        if self.mutate_after:
            self.snap = replace(self.snap, generation="gen2")
        return self.geometry.get(fact.id, ())

    def request(self, status="derived", support=None, proof=None):
        cue = [0.] * 64
        cue[0] = -.75
        cue[1] = -0.
        return Request(self.snap, cue_bytes(cue), "typed_chain", status, .15,
                       tuple(self.facts.values()) if support is None else support,
                       (self.expected_proof if status in ("derived", "fact") else "")
                       if proof is None else proof)


class Detached(unittest.TestCase):
    def setUp(self):
        self.owner = FakeOwner()
        self.readout = Readout(self.owner)

    def test_exact_order_source_role_f64_f32_signed(self):
        result = self.readout.issue(self.owner.request())
        self.assertEqual(result.read_calls, 7)
        self.assertEqual(result.nbytes, 4 * LANE_BYTES)
        self.assertFalse(result.execution_permitted)
        self.assertEqual(tuple((l.fact.id, l.fact.source, l.kind, l.tile) for l in result.lanes),
                         (("f0", "s0", "relation", 0), ("f0", "s0", "context", 1),
                          ("f1", "s1", "relation", 0), ("f1", "s1", "context", 1)))
        self.assertEqual(result.request.input64[8:16], struct.pack("<d", -0.))
        self.assertEqual(result.lanes[1].values64[4:8], struct.pack("<f", -2.))
        self.assertEqual(result.lanes[1].values64[-4:], struct.pack("<f", -0.))
        self.assertEqual(self.readout.consume(result), result)
        self.assertEqual(len(self.owner.calls), 14)
        with self.assertRaises(ValueError):
            self.readout.consume(result)

    def test_no_geometry_nonverified(self):
        for status in ("hypothesis", "unknown", "refused", "refusal", "budget_exhausted"):
            self.owner.calls.clear()
            result = self.readout.issue(self.owner.request(status=status))
            self.assertEqual(result.lanes, ())
            self.assertEqual(result.read_calls, 4)
            self.assertFalse(result.execution_permitted)
            self.readout.consume(result)
            self.assertEqual(self.owner.calls, ["snapshot", ("fact", "f0"),
                ("fact", "f1"), "snapshot"] * 2)

    def test_invalid_claims(self):
        a, b = self.owner.facts.values()
        for args in ({"status":"fact"}, {"support":()}, {"support":(a,a)},
                     {"support":(replace(a, polarity=-1), b)},
                     {"support":(replace(a, status="hypothesis"), b)},
                     {"status":"hypothesis", "proof":"a"*64},
                     {"proof":"bad"}, {"status":[]},
                     {"support":(replace(a, context="foreign"), b)},
                     {"support":(replace(a, scope_version="old"), b)}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.owner.request(**args)

    def test_same_fact_multiple_sources(self):
        a = pin(0)
        b = pin(1, subject=a.subject, obj=a.object)
        self.owner.facts[b.id] = b
        self.owner.geometry[b.id] = (lane(b),)
        result = self.readout.issue(self.owner.request(status="fact"))
        self.assertEqual(tuple(x.fact.source for x in result.lanes), ("s0", "s0", "s1"))
        self.readout.consume(result)

    def test_conflict_verifier_refuses_without_geometry(self):
        self.owner.valid = False
        with self.assertRaisesRegex(ValueError, "unverified/conflicting"):
            self.readout.issue(self.owner.request())
        self.assertNotIn(("lanes", "f0"), self.owner.calls)

    def test_correct_facts_wrong_proof_or_order_refuses(self):
        a,b = self.owner.facts.values()
        for request in (self.owner.request(proof="b" * 64), self.owner.request(support=(b,a))):
            with self.assertRaisesRegex(ValueError, "unverified/conflicting"):
                self.readout.issue(request)

    def test_stale_snapshot_all_four_fields(self):
        for k in ("owner", "generation", "context", "scope_version"):
            with self.subTest(k=k):
                original = self.owner.snap
                issued = self.readout.issue(self.owner.request())
                self.owner.snap = replace(original, **{k:"other"})
                with self.assertRaisesRegex(ValueError, "foreign/stale"):
                    self.readout.consume(issued)
                self.owner.snap = original
                with self.assertRaisesRegex(ValueError, "replayed"):
                    self.readout.consume(issued)

    def test_fact_projection_mutation(self):
        original = self.owner.facts["f0"]
        for k in ("source", "object", "predicate", "version", "id", "context", "status", "scope_version"):
            with self.subTest(k=k):
                issued = self.readout.issue(self.owner.request())
                self.owner.facts["f0"] = replace(original, **{k:"tamper"})
                with self.assertRaisesRegex(ValueError, "stale/mismatched"):
                    self.readout.consume(issued)
                self.owner.facts["f0"] = original

    def test_revalidate_live_proof(self):
        issued = self.readout.issue(self.owner.request())
        self.owner.valid = False
        with self.assertRaisesRegex(ValueError, "unverified/conflicting"):
            self.readout.consume(issued)

    def test_geometry_source_order_and_page_change(self):
        original = self.owner.geometry["f0"]
        for changed in (original[::-1], (replace(original[0], page_revision=1), original[1]),
                        (replace(original[0], weight=.5), original[1]),
                        (replace(original[0], values64=struct.pack("<64f", *([1.]*64))), original[1])):
            with self.subTest(changed=changed):
                issued = self.readout.issue(self.owner.request())
                self.owner.geometry["f0"] = changed
                with self.assertRaisesRegex(ValueError, "geometry changed"):
                    self.readout.consume(issued)
                self.owner.geometry["f0"] = original

    def test_current_proof_without_owner_geometry_refuses(self):
        self.owner.geometry["f0"] = ()
        with self.assertRaisesRegex(ValueError, "no current"):
            self.readout.issue(self.owner.request())

    def test_foreign_lane_rejected(self):
        self.owner.geometry["f0"] = self.owner.geometry["f1"]
        with self.assertRaisesRegex(ValueError, "foreign geometry"):
            self.readout.issue(self.owner.request())

    def test_shared_lane_cannot_count_as_independent(self):
        self.owner.geometry["f1"] = (replace(self.owner.geometry["f0"][0],
                                            fact=self.owner.facts["f1"]),)
        with self.assertRaisesRegex(ValueError, "duplicate physical lane"):
            self.readout.issue(self.owner.request())

    def test_bounded_work_and_payload(self):
        for opts in ({"max_steps": 1}, {"max_lanes": 3}, {"max_bytes": 3*LANE_BYTES}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                Readout(self.owner, **opts).issue(self.owner.request())
        for opts in ({"max_steps":True}, {"max_lanes":65}, {"max_bytes":0}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                Readout(self.owner, **opts)

    def test_mid_resolution_mutation(self):
        self.owner.mutate_after = True
        with self.assertRaisesRegex(ValueError,"foreign/stale"):
            self.readout.issue(self.owner.request())

    def test_foreign_identical_lease_replay_and_close(self):
        request = self.owner.request()
        issued = self.readout.issue(request)
        with self.assertRaisesRegex(ValueError, "outstanding"):
            self.readout.issue(request)
        with self.assertRaisesRegex(ValueError, "foreign/replayed"):
            self.readout.consume(replace(issued))
        with self.assertRaisesRegex(ValueError, "replayed"):
            self.readout.consume(issued)
        fresh = self.readout.issue(request)
        with self.assertRaisesRegex(ValueError, "foreign/replayed"):
            self.readout.consume(issued)
        fresh = self.readout.issue(request)
        self.readout.close()
        with self.assertRaises(ValueError):
            self.readout.consume(fresh)

    def test_low_level_tampered_result(self):
        issued = self.readout.issue(self.owner.request())
        object.__setattr__(issued, "seal", "b"*64)
        with self.assertRaisesRegex(ValueError, "lease tampered"):
            self.readout.consume(issued)

    def test_64d_validation(self):
        for x in ([0.]*63, [0.]*65, [float("nan")]*64, [2.]*64,
                  [True]*64, [10**1000]*64, "x"*64):
            with self.subTest(x=type(x)), self.assertRaises(ValueError):
                cue_bytes(x)
        l = self.owner.geometry["f0"][0]
        for raw in (b"", b"\x00"*256, struct.pack("<64f", *([float("nan")]*64)),
                    struct.pack("<64f", *([float("inf")]*64)), bytearray(l.values64)):
            with self.subTest(length=len(raw)), self.assertRaises(ValueError):
                replace(l, values64=raw)


class Native(unittest.TestCase):
    def fixture(self, width):
        import numpy as np
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore, Layout, HarmonicCode, Event
        from ziwago.memory.native_knowledge_port import lanes
        # Explicit synthetic event *fixture*, never claimed physical. Real
        # NativeKnowledgeCore and the stock port own all geometry generation.
        core = NativeKnowledgeCore(2, Layout(width=width))
        r = np.random.default_rng(width)
        source = HarmonicCode.from_fields(core.layout, tuple(r.standard_normal(n) for n in core.layout.roles))
        activation = core.plan(source, (1., 1.), (0.,0.), (0.,)*4, 2)
        self.assertTrue(core.acquire("native-page", source, activation,
            Event(source.fingerprint, 1, activation.zones[0], 1, 1, .9, True)))
        page, = core.pages
        state_sha = core.fingerprint()
        original = lanes(page.layout,page.payload,page.key,.25)
        binding = NativeBinding(pin(0), page.key, page.revision, page.fingerprint,
            page.event, page.zone, tuple((l.kind,l.index) for l in reversed(original)), .25)
        return source, core, page, state_sha, original, binding

    def test_native_256_and_512_exact_ordered_lanes_no_writes(self):
        n = 0
        for width in (256,512):
            with self.subTest(width=width):
                _,core,page,before,original,binding = self.fixture(width)
                result = native_page_geometry(binding,page)
                self.assertEqual(len(result),len(original))
                for lane,stock in zip(result,reversed(original)):
                    self.assertEqual((lane.kind,lane.tile,lane.values64,lane.weight),
                         (stock.kind,stock.index,stock.values.astype('<f4').tobytes(),stock.weight))
                self.assertEqual(core.fingerprint(),before)
                n += len(result)
        self.assertGreaterEqual(n,12)

    def test_native_stale_binding_after_real_owner_revision(self):
        import numpy as np
        from ziwago.memory.native_knowledge_core import Event
        source, core, page, before, _, binding = self.fixture(256)
        self.assertTrue(native_page_geometry(binding,page))
        source2 = source.replace("relation", np.roll(source.fields[1],1))
        a = core.plan(source2,(1.,1.),(0.,0.),(0.,)*4,2)
        self.assertTrue(core.acquire(page.key, source2, a,
            Event(source2.fingerprint, 2,page.zone,1,1,.9,True), expected_revision=page.revision,role="relation"))
        now, = core.pages
        self.assertNotEqual(now.revision,page.revision)
        self.assertNotEqual(core.fingerprint(),before)
        with self.assertRaisesRegex(ValueError,"stale/foreign"):
            native_page_geometry(binding,now)
        # The old detached Page remains immutable but isn't current authority;
        # by contract callers must resolve from current owner, not archive.

    def test_consume_native_stock_lane_and_provenance(self):
        from ziwago.memory.native_knowledge_port import Lane
        _, core, page, before, original, binding = self.fixture(512)
        owner = FakeOwner()
        owner.expected_support = ("f0",)
        owner.facts = {"f0":binding.fact}
        owner.geometry = {"f0":native_page_geometry(binding,page)}
        adapter = Readout(owner)
        issued = adapter.issue(owner.request(status="fact"))
        plan = adapter.consume_native(issued)
        self.assertFalse(plan.execution_permitted)
        self.assertEqual(len(plan.entries), len(original))
        self.assertEqual(plan.issue_calls, plan.revalidation_calls)
        for entry, stock in zip(plan.entries, reversed(original)):
            self.assertIs(type(entry.lane), Lane)
            self.assertEqual(entry.pin.fact,binding.fact)
            self.assertEqual(entry.pin.page_sha,page.fingerprint)
            self.assertEqual(entry.pin.zone,page.zone)
            self.assertEqual(entry.lane.values.tobytes(),stock.values.tobytes())
            self.assertFalse(entry.lane.values.flags.writeable)
        self.assertEqual(core.fingerprint(),before)
        with self.assertRaises(ValueError):
            adapter.consume_native(issued)

    def test_native_bad_binding_role_tile_fallback(self):
        _,core,page,before,original,binding = self.fixture(256)
        for bad in (replace(binding,page_key="other"),replace(binding,page_revision=1),
                    replace(binding,page_sha="c"*64),replace(binding,page_event="other"),
                    replace(binding,zone=1-page.zone),replace(binding,tiles=(("relation",99),))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                native_page_geometry(bad,page)
        for kw in ({"page_key":"source"},{"tiles":(("collapsed",0),)},
                   {"tiles":(("relation",0),("relation",0))}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                replace(binding,**kw)
        self.assertEqual(core.fingerprint(),before)


if __name__ == "__main__":
    unittest.main()
