"""Run explicitly with the upstream Wave13 index. No structural result grants a timed fact."""

import unittest
from hashlib import sha256
from pathlib import Path

from ..purple_hdvsa_hierarchical_path_v92 import index
from .example import duplicate, new_body, packet, witness
from .path import TimedPaths

LEFT = packet("alice", time=1)
RIGHT = packet("bob", time=2, reverse=True)


def world(reversed_time=False):
    b = new_body()
    changes = duplicate(b, time=2 if reversed_time else 1)
    duplicate(b, "e2", left="david", right="bob", time=1 if reversed_time else 2)
    return b, changes


class PathTests(unittest.TestCase):
    def test_wave13_donor(self):
        self.assertEqual(
            sha256(Path(index.__file__).read_bytes()).hexdigest(),
            "81405bb5e5751118e787e0b80d40c109569289869cef5b9675905d843947aa66",
        )

    def test_order_and_missing(self):
        b, _ = world()
        ok = TimedPaths(b)
        alt, _ = world(True)
        rev = TimedPaths(alt)
        self.assertEqual(ok._index.pack(), rev._index.pack())
        result = ok.resolve(LEFT, RIGHT)
        self.assertEqual((result.status, result.middle), ("observed", "david"))
        self.assertTrue(all(len(f.pins) == 2 for f in result.frames))
        missing = rev.resolve(LEFT, RIGHT)
        self.assertEqual(missing.candidates, ("david",))
        self.assertIsNone(missing.middle)
        self.assertEqual(
            rev.resolve(packet(time=2), packet("bob", time=1, reverse=True)).status,
            "unordered",
        )
        self.assertEqual(
            ok.resolve(
                LEFT, packet("bob", time=2, context="evening", reverse=True)
            ).status,
            "different_episode",
        )

    def test_stale_revocation_and_conflict(self):
        b, changes = world()
        old = TimedPaths(b)
        b.revoke(changes[0].receipt)
        self.assertEqual(old.resolve(LEFT, RIGHT).status, "stale")
        self.assertEqual(
            TimedPaths(b).resolve(LEFT, RIGHT).status, "insufficient_evidence"
        )
        b.write(witness("other", "g3", right="eva"))
        self.assertEqual(TimedPaths(b).resolve(LEFT, RIGHT).status, "conflict")

    def test_slot_renumbering_keeps_opaque_output(self):
        b, _ = world()
        first = TimedPaths(b)
        # New identity sorts before the existing catalog on a separate owner.
        from .body import KnowledgeBody

        c = KnowledgeBody(
            "demo-v1", ["0", "alice", "david", "bob"], {"give": ("agent", "patient")}
        )
        duplicate(c)
        duplicate(c, "e2", left="david", right="bob", time=2)
        duplicate(c, "e0", left="0", right="0", time=0)
        second = TimedPaths(c)
        key = first._entity("alice")
        self.assertNotEqual(
            first._index.lookup["demo"][key], second._index.lookup["demo"][key]
        )
        self.assertEqual(second.resolve(LEFT, RIGHT).middle, "david")


if __name__ == "__main__":
    unittest.main()
