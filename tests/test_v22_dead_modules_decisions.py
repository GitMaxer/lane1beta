from __future__ import annotations

import unittest

import torch

from ziwago.config import GenesisConfig, MotorCfg
from ziwago.cortex.hierarchy import AxonalDelayPolychronousRouter, CorticalHierarchy
from ziwago.motor.pool import MotorPool


class DeadModuleDecisionTests(unittest.TestCase):
    def test_cortical_hierarchy_archived_by_default(self):
        with self.assertRaisesRegex(RuntimeError, "archived.*live path"):
            CorticalHierarchy(GenesisConfig())

    def test_cortical_hierarchy_requires_explicit_opt_in(self):
        h = CorticalHierarchy(GenesisConfig(), allow_experimental=True)
        self.assertIsNotNone(h)

    def test_zero_max_fanout_disables_forward_skip_edges_and_negative_is_rejected(self):
        h = CorticalHierarchy(GenesisConfig(), max_fanout=0, allow_experimental=True)
        assert h.max_fanout == 0
        assert all(source > target for source, target in h.routing_edges)
        with self.assertRaisesRegex(ValueError, "max_fanout must be nonnegative"):
            CorticalHierarchy(GenesisConfig(), max_fanout=-1, allow_experimental=True)

    def test_myelin_consolidation_does_not_rewrite_phase_history_and_reset_clears_it(self):
        router = AxonalDelayPolychronousRouter(
            n_zones=2, routing_edges=[(0, 1)], allow_experimental=True)
        router.ptr = 40
        delayed_index = (router.ptr - int(round(router.edge_delays_ms[(0, 1)]))) % router.ring_len
        router.phase_ring[delayed_index, 0] = 0.9
        router.cur_phases[1] = 1.2
        before = router.phase_ring.clone()
        router.consolidate_myelin()
        torch.testing.assert_close(router.phase_ring, before)

        router.polychronous_registry[(0, 1, 1, 2)] = 1.0
        router.tick_count = 8
        router.reset_state()
        assert router.tick_count == 0
        assert router.ptr == 0
        assert not router.polychronous_registry
        assert torch.count_nonzero(router.phase_ring) == 0

    def test_hierarchy_reset_clears_hub_and_router_dynamic_state(self):
        h = CorticalHierarchy(GenesisConfig(), allow_experimental=True)
        h.hub_state.fill_(1.0)
        h.polychronous_router.tick_count = 5
        h.polychronous_router.polychronous_registry[(0, 1, 1, 2)] = 0.5
        h.reset_state(batch=2)
        assert h.hub_state.shape == (2, h.d_hub)
        assert torch.count_nonzero(h.hub_state) == 0
        assert h.polychronous_router.tick_count == 0
        assert not h.polychronous_router.polychronous_registry

    def test_motor_pool_archived_by_default(self):
        with self.assertRaisesRegex(RuntimeError, "archived.*live path"):
            MotorPool(4, 2, 2, 2, MotorCfg())

    def test_motor_pool_requires_explicit_opt_in(self):
        pool = MotorPool(4, 2, 2, 2, MotorCfg(), allow_experimental=True)
        self.assertEqual(pool.vocab, 4)


if __name__ == "__main__":
    unittest.main()
