import unittest
from types import SimpleNamespace

import torch

from ziwago.cortex.spiking_language import SpikingLanguageLoop


class _MoEStub:
    neurons_per_column = 8
    n_columns = 2


def _output(seed, ticks, *, active=True):
    generator = torch.Generator().manual_seed(seed)
    frames = []
    for tick in range(ticks):
        population = torch.rand((1, 8), generator=generator)
        winners = torch.tensor([0, -1]) if active else torch.tensor([-1, -1])
        spikes = torch.zeros((2, 1, 8))
        if active:
            spikes[0, 0, tick % 8] = 1.0
        frames.append(SimpleNamespace(
            tick_id=tick + 1,
            mesh_activity=population,
            mesh_winner_zones=winners,
            spikes_by_zone=spikes,
        ))
    return SimpleNamespace(zone_event_frames=tuple(frames))


class SLLPoolBeforeProjectionV7Tests(unittest.TestCase):
    def _pair(self, seed, tokens):
        baseline = SpikingLanguageLoop(_MoEStub(), seed=seed, pool_before_projection=False)
        pooled = SpikingLanguageLoop(_MoEStub(), seed=seed, pool_before_projection=True)
        for loop in (baseline, pooled):
            loop.ensure_tokens(tokens)
            loop.learning_enabled = False
        torch.manual_seed(seed + 100)
        weights = torch.randn_like(baseline.w_projector) * 0.1
        baseline.w_projector.copy_(weights)
        pooled.w_projector.copy_(weights)
        return baseline, pooled

    def test_features_logits_and_winners_match_for_short_and_long_windows(self):
        tokens = [11, 23, 37, 49, 61, 73]
        for ticks in (1, 4, 17):
            baseline, pooled = self._pair(900 + ticks, tokens)
            out = _output(1200 + ticks, ticks)
            base_logits = baseline.predict(out, tokens)
            pool_logits = pooled.predict(out, tokens)
            self.assertTrue(torch.allclose(baseline.last_features, pooled.last_features,
                                           rtol=0.0, atol=1e-6))
            self.assertTrue(torch.allclose(base_logits, pool_logits, rtol=0.0, atol=1e-5))
            self.assertEqual(baseline.last_spike_nonzero, pooled.last_spike_nonzero)
            self.assertEqual(baseline.last_mesh_vector_tick_ids,
                             pooled.last_mesh_vector_tick_ids)

    def test_silent_long_window_remains_silent_and_zero(self):
        tokens = [11, 23]
        baseline, pooled = self._pair(1402, tokens)
        out = _output(1403, 17, active=False)
        baseline.predict(out, tokens)
        pooled.predict(out, tokens)
        self.assertFalse(pooled.last_spike_nonzero)
        self.assertEqual(pooled.last_mesh_winner_count, 0)
        self.assertEqual(float(pooled.last_features.norm()), 0.0)
        self.assertTrue(torch.equal(baseline.last_features, pooled.last_features))

    def test_option_is_serialized_and_old_state_preserves_constructor_default(self):
        source = SpikingLanguageLoop(_MoEStub(), seed=1501, pool_before_projection=True)
        source.ensure_tokens([11, 23])
        state = source.export_state_dict()
        self.assertIs(state["pool_before_projection"], True)

        old_state = dict(state)
        old_state.pop("pool_before_projection")
        restored = SpikingLanguageLoop(_MoEStub(), seed=1502, pool_before_projection=True)
        restored.load_state_dict(old_state, remove_missing_attributes=True)
        self.assertIs(restored.pool_before_projection, True)

        saved = source.export_state_dict()
        restored.pool_before_projection = False
        restored.load_state_dict(saved)
        self.assertIs(restored.pool_before_projection, True)


if __name__ == "__main__":
    unittest.main()
