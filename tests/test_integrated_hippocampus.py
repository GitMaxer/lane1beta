"""§8.1 миграция: merged DualHippocampus в живом IntegratedOrganism за флагом v20.

Целевой контейнер — НЕ organism/genesis.py (как писал ранний план §8.1): genesis
архивирован как мёртвый (§8.7), живой оркестратор v20 — IntegratedOrganism.
Подключено по тому же opt-in контракту, что М-4/М-8 (volume/intero/limbic):

  * default off → hippo=None, da_phasic/ne не меняются, бит-идентично v19;
  * причинный актуатор: новизна CA1 (VTA DA burst) → da_phasic (3-й фактор
    пластичности, synapse.py:502, измерен причинным в М-8);
  * эпизодическая память оживает через record_credit (живой хук v14:3055):
    resonance/VSA-DHT retrieval читаются, а не только пишутся (§8.1);
  * отрицательный результат (честно, НЕ оживлён): NE-burst → ne. В свежем v20
    ne инвариантен (тоническое насыщение реле + stochastic off нейрона) — мёртвый
    провод по AGENTS.md §7, тот же результат, что в лимбике (М-8);
  * телеметрия exposes resonance/mismatch/decision/novelty/recall/capacities
    (нет «тихих режекторов», AGENTS.md §6).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_v19_spiking_language import tiny_core
from ziwago.organism.integrated import IntegratedOrganism, IntegrationConfig
from ziwago.memory.hippocampus import Hippocampus


def _run(ticks=4, plastic=False, seed=0, record=False, **cfg):
    """Новизна каждый такт (случайный EC-вход из отдельного генератора), чтобы
    CA1-компаратор давал ненулевой mismatch → VTA burst. Одинаковые входы для
    off/on гарантированы выделенным генератором, независимым от RNG конструкции."""
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(**cfg))
    core.life.training_active = plastic
    g = torch.Generator().manual_seed(seed)
    out = None
    for _ in range(ticks):
        x = torch.randn(64, generator=g)
        out = core.life.tick(core, x)
        if record:
            core.life.record_credit(core, x, out, loss=0.5)
    return core


class ConfigValidationTests(unittest.TestCase):
    def test_invalid_n_ec_rejected(self):
        for bad in (0, -4, 3.5, True):
            with self.assertRaises(ValueError):
                IntegrationConfig(hippo_n_ec=bad)

    def test_invalid_theta_mode_rejected(self):
        with self.assertRaises(ValueError):
            IntegrationConfig(hippo_theta_mode="warp")

    def test_invalid_theta_cycle_steps_rejected(self):
        for bad in (0.0, -8.0, float("inf")):
            with self.assertRaises(ValueError):
                IntegrationConfig(hippo_theta_cycle_steps=bad)

    def test_negative_novelty_gain_rejected(self):
        for bad in (-0.1, float("nan")):
            with self.assertRaises(ValueError):
                IntegrationConfig(hippo_novelty_da_gain=bad)


class MeshChemistryWiringTests(unittest.TestCase):
    def test_extended_receptor_profiles_reach_column_conductance_gates(self):
        from unittest.mock import patch

        core = tiny_core()
        da_profile = {"d1_nmda_boost": 1.8, "d2_flexibility": 0.4,
                      "d1_act": 0.8, "d2_act": 0.4}
        ne_profile = {"alpha2a_tonus": 0.6, "network_reset": 0.2}
        with patch.object(core.life.xchem, "d1_d2_profile", return_value=da_profile) as da_source, \
                patch.object(core.life.xchem, "ne_receptor_profile", return_value=ne_profile) as ne_source, \
                patch.object(core.life.xchem, "snr_boost", return_value=1.8) as ox_source:
            out = core.life.present_fast(core, torch.ones(64))

        self.assertTrue(da_source.called and ne_source.called and ox_source.called)
        frame = out.zone_event_frames[0]
        self.assertEqual(frame.chemistry.global_state["d1_nmda_boost"], 1.8)
        self.assertEqual(frame.chemistry.global_state["d2_flexibility"], 0.4)
        self.assertEqual(frame.chemistry.global_state["alpha2a_tonus"], 0.6)
        self.assertEqual(frame.chemistry.global_state["network_reset"], 0.2)
        self.assertEqual(frame.chemistry.global_state["snr_boost"], 1.8)
        for column_id in frame.active_zone_ids:
            col = core.moe_cortex.columns[column_id]
            stats = col.last_phase1_stats
            self.assertEqual(col._mod_ctx["d1_nmda_boost"], 1.8)
            self.assertEqual(col._mod_ctx["d2_flexibility"], 0.4)
            self.assertEqual(col._mod_ctx["alpha2a_tonus"], 0.6)
            self.assertEqual(col._mod_ctx["alpha2a_reference_tonus"], 0.6)
            self.assertEqual(col._mod_ctx["network_reset"], 0.2)
            self.assertEqual(col._mod_ctx["snr_boost"], 1.8)
            self.assertEqual(stats["d1_nmda_boost"], 1.8)
            self.assertEqual(stats["d2_flexibility"], 0.4)
            self.assertEqual(stats["alpha2a_recurrent_delta"], 0.0)
            self.assertEqual(stats["network_reset"], 0.2)
            self.assertEqual(stats["snr_boost"], 1.8)
            self.assertGreater(stats["ff_modulator_gain"], 1.0)
            self.assertNotEqual(stats["recurrent_modulator_gain"], 1.0)

    def test_alpha2a_receptor_changes_only_pfc_recurrent_gate_and_isolates_by_switch(self):
        def run(alpha2a_enabled, gradient):
            core = tiny_core()
            col = core.moe_cortex.columns[0]
            col.zcfg.g = gradient
            col._mod_ctx = {
                "ach": 0.5,
                "d1_nmda_boost": 1.0,
                "d2_flexibility": 0.0,
                "alpha2a_tonus": 0.8,
                "alpha2a_reference_tonus": 0.4,
                "column_alpha2a_enabled": alpha2a_enabled,
                "network_reset": 0.2,
                "snr_boost": 1.0,
            }
            col.step(torch.zeros(1, 64), torch.zeros(1, 32),
                     f_mod=0.0, vip_mod=0.0, learn=False)
            return col.last_phase1_stats

        pfc_on = run(True, 0.95)
        pfc_off = run(False, 0.95)
        self.assertAlmostEqual(pfc_on["alpha2a_recurrent_delta"], 0.4)
        self.assertAlmostEqual(
            pfc_on["recurrent_modulator_gain"] - pfc_off["recurrent_modulator_gain"],
            0.4,
        )
        self.assertEqual(pfc_on["ff_modulator_gain"], pfc_off["ff_modulator_gain"])
        self.assertEqual(pfc_on["network_reset"], pfc_off["network_reset"])

        sensory_on = run(True, 0.25)
        sensory_off = run(False, 0.25)
        self.assertEqual(sensory_on["alpha2a_recurrent_delta"], 0.0)
        self.assertEqual(
            sensory_on["recurrent_modulator_gain"],
            sensory_off["recurrent_modulator_gain"],
        )

    def test_negative_reward_5ht_raises_action_threshold(self):
        core = tiny_core()
        actions = core.life.actions
        context = torch.zeros(64)
        no_evidence = torch.zeros(actions.n_actions)
        action_modulators = lambda bundle: {
            key: bundle[key] for key in ("da", "ach", "ado", "ox", "ht", "awake")}
        before = actions.step(
            context, no_evidence, modulators=action_modulators(core.chemistry.bundle()),
            uncertainty=0.0)

        rewarded = core.chemistry.reward(-1.0)
        after = actions.step(
            context, no_evidence, modulators=action_modulators(rewarded), uncertainty=0.0)

        self.assertAlmostEqual(core.chemistry.last_reward["ht_delta"], 0.02)
        self.assertEqual(core.chemistry.last_reward["delta"],
                         core.chemistry.last_reward["da_phasic_delta"])
        self.assertAlmostEqual(rewarded["da_phasic"], -core.chemistry.physiology_cfg.phasic_reward_gain)
        self.assertGreater(after["threshold"], before["threshold"])
        self.assertAlmostEqual(
            after["threshold"] - before["threshold"],
            actions.cfg.decision_threshold * actions.cfg.ht_gain * 0.02
            / (1.0 + actions.cfg.ox_gain * rewarded["ox"]),
        )

    def test_present_delivers_enriched_da_to_mesh_with_token_credit(self):
        from unittest.mock import patch

        core = tiny_core()
        core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=3))
        loop = core.spiking_language_loop
        loop.ensure_tokens([7, 8])
        core.chemistry.reward(1.0)
        out = core.life.present(core, torch.ones(64), plastic_override=True)
        frames = out.zone_event_frames
        base = core.modulator_bundle()
        self.assertGreater(frames[-1].chemistry.global_state["da_phasic"], base["da_phasic"])
        mesh = core.moe_cortex.synaptic_mesh
        with patch.object(mesh, "learn", wraps=mesh.learn) as receiver:
            result = loop.learn(out, 8, [7, 8], modulators=base)
        receiver.assert_called_once()
        actual = receiver.call_args.kwargs["plasticity_by_tick"]
        self.assertEqual(len(actual), 3)
        self.assertEqual([(s.tick_id, s.da_phasic) for s in actual],
                         [(f.tick_id, f.chemistry.global_state["da_phasic"]) for f in frames])
        self.assertEqual(result["mesh_da_phasic_ticks"], 3)
        self.assertAlmostEqual(result["mesh_da_phasic_sum"], sum(s.da_phasic for s in actual))

    def test_branch_restores_phasic_sender_and_receiver_reads_same_tick(self):
        core = tiny_core()
        x = torch.linspace(-1, 1, 64)
        parent = core.export_language_dynamic_state(include_synapse_matrices=False)

        def branch(enabled):
            core.mesh_phasic_da_enabled = enabled
            core.chemistry.reward(1.0)
            frame, = core.life.present_fast(core, x).zone_event_frames
            chemistry = frame.chemistry
            expected = (core.chemistry.s.da_phasic
                        + core.life.cfg.hippo_novelty_da_gain * core.life._last_hippo.hippo.vta_da_burst
                        + core.life.cfg.limbic_da_valence_gain * core.life._last_limbic.valence)
            self.assertAlmostEqual(chemistry.global_state["da_phasic"], expected)
            col = core.moe_cortex.columns[frame.active_zone_ids[0]]
            self.assertAlmostEqual(col._mod_ctx["da_phasic"], expected)
            self.assertEqual(frame.tick_id, core.chemistry.tick)
            sample = chemistry.plasticity_at(frame.tick_id)
            self.assertAlmostEqual(sample.da_phasic, expected if enabled else 0.0)
            return chemistry, sample

        first, enabled = branch(True)
        self.assertNotEqual(enabled.da_phasic, 0.0)
        core.load_language_dynamic_state(parent)
        second, disabled = branch(False)
        self.assertEqual(first.global_state, second.global_state)
        self.assertTrue(torch.equal(first.zone_state, second.zone_state))
        self.assertEqual(first.plasticity_at(first.tick_id), enabled)
        self.assertEqual((enabled.tick_id, enabled.nmda_gain), (disabled.tick_id, disabled.nmda_gain))

    def test_integrated_tick_passes_ne_reference_and_runtime_ablation(self):
        core = tiny_core()
        core.enable_integrated_organism(config=IntegrationConfig())

        out = core.life.tick(core, torch.ones(64))
        frame = out.zone_event_frames[0]
        reference = float(core.chemistry.physiology_cfg.ne_baseline)
        self.assertEqual(frame.chemistry.reference_state["ne"], reference)
        self.assertEqual(
            frame.chemistry.reference_state["alpha2a_tonus"],
            core.life.xchem.ne_receptor_profile(reference, surprise=0.0)["alpha2a_tonus"],
        )
        self.assertNotIn("ne_baseline", frame.chemistry.global_state)
        expected = 1.0 + (
            float(frame.chemistry.global_state["ne"])
            / (float(frame.chemistry.global_state["ne"]) + reference)
            - 0.5
        ) * frame.prediction_error_by_zone
        torch.testing.assert_close(frame.mesh_ne_surprise_gain, expected)

        core.mesh_ne_surprise_gain_enabled = False
        out = core.life.tick(core, torch.ones(64))
        torch.testing.assert_close(
            out.zone_event_frames[0].mesh_ne_surprise_gain,
            torch.ones(core.moe_cortex.n_columns),
        )


class OptInIsolationTests(unittest.TestCase):
    """ЕДИНЫЙ КОНТУР (13.11): дуальный гиппокамп включён по умолчанию.

    Раньше он был выключен флагом, то есть написанный и измеренный модуль не
    участвовал в живом контуре. Теперь он создаётся всегда; отключение —
    явный opt-out.
    """

    def test_default_on_creates_owner(self):
        org = IntegratedOrganism(2, 64, 32, cfg=IntegrationConfig())
        self.assertIsNotNone(org.hippo)
        self.assertIsNone(org._last_hippo)   # ещё ни одного тика

    def test_explicit_opt_out_creates_nothing(self):
        org = IntegratedOrganism(2, 64, 32, cfg=IntegrationConfig(dual_hippocampus_enabled=False))
        self.assertIsNone(org.hippo)
        self.assertIsNone(org._last_hippo)

    def test_telemetry_enabled_by_default(self):
        core = _run()
        self.assertTrue(core.life.telemetry(core)["dual_hippocampus"]["enabled"])

    def test_opt_out_telemetry_disabled(self):
        core = _run(dual_hippocampus_enabled=False)
        self.assertEqual(core.life.telemetry(core)["dual_hippocampus"], {"enabled": False})

    def test_enabled_constructs_owner(self):
        org = IntegratedOrganism(2, 64, 32, cfg=IntegrationConfig(dual_hippocampus_enabled=True))
        self.assertIsNotNone(org.hippo)
        self.assertIsInstance(org.hippo.episodic, Hippocampus)
        self.assertEqual(org.hippo.n_ec, 64)
        self.assertEqual(org.hippo.theta.mode, "token")

    def test_flags_are_independent(self):
        only_hippo = IntegratedOrganism(2, 64, 32, cfg=IntegrationConfig(
            dual_hippocampus_enabled=True, limbic_enabled=False, interoception_enabled=False))
        self.assertIsNotNone(only_hippo.hippo)
        self.assertIsNone(only_hippo.limbic)
        self.assertIsNone(only_hippo.intero)
        only_limbic = IntegratedOrganism(2, 64, 32, cfg=IntegrationConfig(
            dual_hippocampus_enabled=False, limbic_enabled=True, interoception_enabled=False))
        self.assertIsNone(only_limbic.hippo)
        self.assertIsNotNone(only_limbic.limbic)
        self.assertIsNone(only_limbic.intero)

    def test_off_da_phasic_and_ne_unchanged(self):
        off = _run(dual_hippocampus_enabled=False, limbic_enabled=False)
        self.assertIsNone(off.life.hippo)
        # Без флага актуатор не проводится: da_phasic — только базовая химия.
        base = off.moe_cortex.columns[0]._mod_ctx["da_phasic"]
        self.assertAlmostEqual(base, off.chemistry.bundle()["da_phasic"], places=7)


class HippocampusCausalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_novelty_da_augments_da_phasic(self):
        off = _run(dual_hippocampus_enabled=False)
        on = _run(dual_hippocampus_enabled=True)
        da_off = off.moe_cortex.columns[0]._mod_ctx["da_phasic"]
        da_on = on.moe_cortex.columns[0]._mod_ctx["da_phasic"]
        burst = on.life._last_hippo.hippo.vta_da_burst
        self.assertGreater(burst, 0.0)
        self.assertAlmostEqual(da_on, da_off + 0.5 * burst, places=6)

    def test_zero_gain_is_bit_identical(self):
        """Нулевой вклад новизны ⇒ DA-канал совпадает с выключенным гиппокампом."""
        off = _run(ticks=6, plastic=True, dual_hippocampus_enabled=False)
        zero = _run(ticks=6, plastic=True, dual_hippocampus_enabled=True,
                    hippo_novelty_da_gain=0.0)
        self.assertEqual(off.moe_cortex.columns[0]._mod_ctx["da_phasic"],
                         zero.moe_cortex.columns[0]._mod_ctx["da_phasic"])

    def test_plasticity_diverges_causally(self):
        off = _run(ticks=8, plastic=True, dual_hippocampus_enabled=False)
        on = _run(ticks=8, plastic=True, dual_hippocampus_enabled=True)
        w_off = off.moe_cortex.columns[0].w_ff.w_fast
        w_on = on.moe_cortex.columns[0].w_ff.w_fast
        self.assertGreater(float((w_on - w_off).abs().mean()), 1e-9)

    def test_ne_not_wired_negative_result(self):
        # Отрицательный результат: гиппокамп НЕ модулирует ne (мёртвый провод в v20).
        off = _run(dual_hippocampus_enabled=False)
        on = _run(dual_hippocampus_enabled=True)
        self.assertEqual(off.moe_cortex.columns[0]._mod_ctx["ne"],
                         on.moe_cortex.columns[0]._mod_ctx["ne"])

    def test_telemetry_exposes_state(self):
        core = _run(dual_hippocampus_enabled=True)
        ht = core.life.telemetry(core)["dual_hippocampus"]
        self.assertTrue(ht["enabled"])
        for key in ("resonance", "mismatch", "decision", "novelty_da", "novelty_ne",
                    "recalled_episode_ids", "concept_chain", "tick_n", "vsa_capacity",
                    "n_ec", "novelty_da_gain", "theta_mode"):
            self.assertIn(key, ht)
        self.assertNotIn("fast_inference_refresh_interval", ht)
        self.assertNotIn("fast_inference_refreshed_last_step", ht)
        self.assertIn(ht["decision"], {"accept", "regenerate", "ask", "unknown"})


class EpisodicMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_record_credit_stores_and_exact_episode_resonates(self):
        core = tiny_core()
        core.enable_integrated_organism(config=IntegrationConfig(dual_hippocampus_enabled=True))
        core.life.training_active = True
        g = torch.Generator().manual_seed(3)
        x = torch.randn(64, generator=g)
        out = core.life.tick(core, x)
        stored_ec = core.life._last_hippo.hippo.ec.detach().clone()
        self.assertAlmostEqual(core.life._last_hippo.resonance, 0.0, places=5)
        core.life.record_credit(core, x, out, loss=0.5, store_hippocampus=True)
        self.assertEqual(len(core.life.hippo.episodic.episodes), 1)
        verified = core.life.hippo.verify(stored_ec)
        self.assertGreater(verified["resonance"], 0.5)

    def test_record_credit_requires_explicit_episode_boundary(self):
        core = tiny_core()
        core.enable_integrated_organism(config=IntegrationConfig(dual_hippocampus_enabled=True))
        core.life.training_active = True
        x = torch.randn(64, generator=torch.Generator().manual_seed(31))
        out = core.life.tick(core, x)
        core.life.record_credit(core, x, out, loss=0.5)
        self.assertEqual(len(core.life.hippo.episodic.episodes), 0)

    def test_language_episode_is_deduplicated_and_keeps_real_codes_and_concepts(self):
        core = tiny_core()
        core.enable_integrated_organism(config=IntegrationConfig(dual_hippocampus_enabled=True))
        core.life.training_active = True
        x = torch.randn(64, generator=torch.Generator().manual_seed(41))
        out = core.life.tick(core, x)
        h = core.life._last_hippo.hippo
        language_payload = {
            "query": torch.randn(64, generator=torch.Generator().manual_seed(42)),
            "target_ids": [101, 202, 50256],
            "key": "prompt:101-202-eos",
        }
        store_results = []
        for _ in range(2):
            store_results.append(core.life.record_credit(
                core, x, out, loss=0.5, concepts=["arlington", "schools"],
                language_episode=language_payload, store_hippocampus=True))

        episodic = core.life.hippo.episodic
        dht = episodic.vsa_dht
        self.assertEqual(store_results, [True, False])
        self.assertEqual(len(episodic.episodes), 1)
        self.assertEqual(len(dht.episodes_vsa), 1)
        expected_codes = episodic.modality_codes(h.ec, h.dg, h.ca3)
        actual_ep_id = dht._last_stored_ep_id
        self.assertIsNotNone(actual_ep_id)
        self.assertEqual(dht.episode_slot_codes[actual_ep_id], tuple(expected_codes))
        self.assertEqual(dht.episode_to_concepts[actual_ep_id], ["arlington", "schools"])
        stored_payload = episodic.episodes[0][5]
        original_dht_id = stored_payload.pop("dht_episode_id")
        repair = episodic.repair_language_episode_dht_links()
        self.assertEqual(repair["linked_to_existing_dht"], 1)
        self.assertEqual(repair["new_dht_entries"], 0)
        self.assertEqual(stored_payload["dht_episode_id"], original_dht_id)

        # When the legacy DHT entry itself is absent, migrate by registering
        # the episode's real EC/DG/CA3 address and report that mutation.
        from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
        episodic.vsa_dht = SBCVSAShardedHippocampus(
            n_shards=4, n_blocks=16, block_len=64, shard_capacity=64, seed=911)
        stored_payload.pop("dht_episode_id")
        created = episodic.repair_language_episode_dht_links()
        self.assertEqual(created["new_dht_entries"], 1)
        self.assertEqual(created["unlinked_remaining"], 0)
        self.assertIn(stored_payload["dht_episode_id"], episodic.vsa_dht.episodes_vsa)

    def test_fast_path_refreshes_dual_hippocampus_on_each_full_tick(self):
        core = tiny_core()
        core.enable_integrated_organism(config=IntegrationConfig(dual_hippocampus_enabled=True))
        life = core.life
        x = torch.randn(64, generator=torch.Generator().manual_seed(43))
        before = life.hippo.tick_n
        steps = 3
        for _ in range(steps):
            life.present_fast(core, x, concepts=["example"])
        self.assertEqual(life.hippo.tick_n - before, steps)
        self.assertIsNotNone(life._last_hippo)
        self.assertNotIn("fast_inference_refresh_interval", life._hippo_telemetry())

    def test_vsa_dht_retrieval_reads_stored_episodes(self):
        """Записанный эпизод должен читаться поиском (после открытия θ-гейта).

        Трек B (13.11) ввёл настоящий θ-гейт: реколл разрешён ОДИН раз за
        θ-цикл (8 токенов), поэтому поиск запускается не с первого тика.
        """
        core = tiny_core()
        core.enable_integrated_organism(config=IntegrationConfig(dual_hippocampus_enabled=True))
        core.life.training_active = True
        g = torch.Generator().manual_seed(5)
        x = torch.randn(64, generator=g)
        out = core.life.tick(core, x)
        core.life.record_credit(core, x, out, loss=0.5, store_hippocampus=True)
        recalled = []
        observed_scores = []
        for _ in range(12):                      # проходим θ-цикл целиком
            core.life.tick(core, x)
            again = core.life._last_hippo
            self.assertEqual(len(again.recalled_episode_ids), len(again.recall_scores))
            recalled.extend(again.recalled_episode_ids)
            observed_scores.extend(again.recall_scores)
        self.assertIn(0, recalled)
        # Scores belong to the successful recall tick, not necessarily the
        # last tick: an earlier concept/LSH PPR recall can spend the theta gate.
        self.assertGreater(len(observed_scores), 0)

    def test_off_stores_no_episodes(self):
        core = _run(record=True, dual_hippocampus_enabled=False)
        self.assertIsNone(core.life.hippo)
        self.assertEqual(core.life.telemetry(core)["dual_hippocampus"], {"enabled": False})


if __name__ == "__main__":
    unittest.main()
