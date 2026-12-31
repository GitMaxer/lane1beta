"""Wave17 compatibility tests on the integrated HKB, not historical replay.

The archived probe CLIs still require their historical source digest. These
checks intentionally exercise the current HKB without assigning the old pin.
"""
from dataclasses import FrozenInstanceError

import numpy as np

from . import contracts
from .bridge import FrozenProjection, chart
from .packet import pack
from .weights_probe import WIDTH


class IntegratedRead(contracts.BoundRead):
    @classmethod
    def setUpClass(cls):
        # Same immutable calibration fixture, current integrated memory.
        cls.roles = chart(45)
        cls.sensory = np.eye(WIDTH, dtype=np.float32)[:4].copy()
        cls.sensory[3] = (cls.sensory[0] + cls.sensory[2]) / 2
        cls.proj = FrozenProjection(cls.roles, cls.sensory)

    def test_receipt_and_dual_immutable(self):
        frame = self.map.separate(np.array([0], dtype=np.uint8))
        with self.assertRaises(ValueError):
            frame.signal.flags.writeable = True
        projector = self.map.plan[0][1]
        with self.assertRaises(ValueError):
            projector.flags.writeable = True
        with self.assertRaises(FrozenInstanceError):
            self.map.plan = {}
        with self.assertRaises(FrozenInstanceError):
            self.map.generation = "forged"
        with self.assertRaises(FrozenInstanceError):
            self.map.memory = self.mem.refresh()
        self.assertEqual(self.map.separate(np.array([0], dtype=np.uint8)).status, ("supported",))


class IntegratedRouting(contracts.Routing):
    def test_nonunit_and_extreme_input_refuse(self):
        self.keys[0, 0] *= 0.1
        for policy in ("threshold", "residual", "relative"):
            with self.assertRaises(ValueError):
                pack(self.q, self.keys, policy=policy)
        self.keys[0, 0] *= 10
        self.q[0, -1] = 1e200
        with self.assertRaises(ValueError):
            pack(self.q, self.keys)
