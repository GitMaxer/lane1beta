"""М-4: оживлённая объёмная химия NO/H2S + пул агентов.

Измерено до правки (прибор живости, AGENTS.md §7):
  * живая колонка УЖЕ читает эффекторы из mod_ctx (column.py: nmda_gain,
    histamine, vth_shift, gaba_tonic, rate_ceiling, ahp_block, bdnf) и
    _no_ltp_field, но в v20 IntegratedOrganism они НЕ заполнялись → нейтральные
    дефолты (nmda_gain=1.0, _no_ltp_field=None) = мёртвый провод;
  * IntegratedOrganism owns and consumes the extended chemistry and volume fields.

Контракты:
  * integrated default on; explicit opt-out → xchem/volume=None, ctx не меняется;
  * on → эффекторы в mod_ctx причинно меняют дендритные токи (i_ff/i_fb/v_a);
  * NO LTP поле раздаётся активным колонкам, форма и диапазон верны;
  * телеметрия exposes все концентрации агентов (нет «тихих режекторов»).

Отрицательный результат (честно): спайковый выход и Ca-след в свежей tiny_core
НЕ меняются (ca = ca*(1-dt/tau)+s, neuron.py:279 — Ca управляется спайками, а
спайки задаются навязанным соматическим драйвом). Причинность доказана на
дендритных токах, не на Ca. На обученных весах эффект дойдёт до спайков.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_v19_spiking_language import tiny_core
from ziwago.organism.integrated import IntegratedOrganism, IntegrationConfig
from ziwago.chemistry.volume import VolumeTransmission
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg


def _run(enabled, ticks=6):
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(volume_chemistry_enabled=enabled))
    for _ in range(ticks):
        core.life.tick(core, torch.ones(64) * 0.3)
    return core


class OptInIsolationTests(unittest.TestCase):
    def test_default_on_creates_owners(self):
        """ЕДИНЫЙ КОНТУР (13.11): объёмная химия включена по умолчанию.

        Раньше модуль был написан, но выключен флагом по умолчанию — при
        живом `OrganismPhysiology` (единственный владелец DA/NE/ACh) это был
        «призрак». Теперь он создаётся всегда, а отключение — явный opt-out.
        """
        org = IntegratedOrganism(2, 64, 32, cfg=IntegrationConfig())
        self.assertIsNotNone(org.xchem)
        self.assertIsNotNone(org.volume)
        self.assertEqual(org.volume.n, 2 * 32)

    def test_explicit_opt_out_creates_nothing(self):
        """Явное отключение по-прежнему возможно и ничего не создаёт."""
        org = IntegratedOrganism(2, 64, 32, cfg=IntegrationConfig(volume_chemistry_enabled=False))
        self.assertIsNone(org.xchem)
        self.assertIsNone(org.volume)
        self.assertEqual(org._update_extended_chemistry({"ne": 0.3, "ach": 0.4, "p_release": 1.0},
                                                        torch.ones(64), ne_baseline=0.3), {})

    def test_off_ctx_and_columns_unchanged(self):
        core = _run(False)
        col = core.moe_cortex.columns[0]
        self.assertNotIn("nmda_gain", col._mod_ctx)
        self.assertIsNone(getattr(col, "_no_ltp_field", None))
        self.assertIsNone(getattr(col, "_vol_eject", None))
        for column in core.moe_cortex.columns:
            for syn in (column.w_ff, column.w_rec, column.w_fb):
                self.assertEqual(syn.glutamine_rate, 1.0)
            self.assertIsNone(getattr(column, "_vol_h2s", None))
        self.assertEqual(core.life.telemetry(core)["volume_chemistry"], {"enabled": False})

    def test_enabled_constructs_owners(self):
        org = IntegratedOrganism(2, 64, 32, cfg=IntegrationConfig(volume_chemistry_enabled=True))
        self.assertIsNotNone(org.xchem)
        self.assertIsNotNone(org.volume)
        self.assertEqual(org.volume.n, 2 * 32)


class CausalEffectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_metaplastic_h2s_vector_and_scalar_validation(self):
        syn = GenesisSynapse(4, 4, USSynapseCfg())
        syn.set_metaplastic(
            gc=0.0, e2=0.0, h2s=torch.tensor([0.0, 0.25, 0.5, 1.0]),
            zn=0.0, mg=0.0)
        expected = torch.full((4,), syn.cfg.theta_m0) - 0.2 * torch.tensor(
            [0.0, 0.25, 0.5, 1.0])
        torch.testing.assert_close(syn.theta_m, expected)

        before = syn.theta_m.clone()
        with self.assertRaises(ValueError):
            syn.set_metaplastic(
                gc=float("nan"), e2=0.0, h2s=0.5, zn=0.0, mg=0.0)
        torch.testing.assert_close(syn.theta_m, before)

        with self.assertRaises(ValueError):
            syn.set_metaplastic(
                gc=0.0, e2=0.0,
                h2s=torch.full((3,), 0.5), zn=0.0, mg=0.0)

    def test_effectors_populate_mod_ctx(self):
        core = _run(True)
        mc = core.moe_cortex.columns[0]._mod_ctx
        for key in ("nmda_gain", "disinhibition", "histamine", "vth_shift",
                    "gaba_tonic", "rate_ceiling", "bdnf"):
            self.assertIn(key, mc)
        self.assertNotAlmostEqual(mc["nmda_gain"], 1.0, places=3)

    def test_dendritic_currents_change_causally(self):
        off = _run(False).moe_cortex.columns[0].pyr
        on = _run(True).moe_cortex.columns[0].pyr
        # p_release<1 масштабирует AMPA (i_ff), nmda_gain<1 масштабирует NMDA (i_fb)
        self.assertGreater(float(off.last_i_ff.abs().mean()), float(on.last_i_ff.abs().mean()))
        self.assertNotAlmostEqual(float(off.last_i_fb.abs().mean()),
                                  float(on.last_i_fb.abs().mean()), places=5)
        self.assertNotAlmostEqual(float(off.v_a.mean()), float(on.v_a.mean()), places=4)

    def test_p_release_scaled_by_agent_pool(self):
        off = _run(False).moe_cortex.columns[0]._mod_ctx["p_rel"]
        on = _run(True).moe_cortex.columns[0]._mod_ctx["p_rel"]
        self.assertLess(on, off)  # NPY/Dyn/AEA/Gal супрессия P_release

    def test_glutamine_changes_live_synaptic_resource_recovery(self):
        def run(glutamine):
            core = tiny_core()
            core.enable_integrated_organism(
                config=IntegrationConfig(volume_chemistry_enabled=True))
            core.life.xchem.l.glutamine = glutamine
            core.life.tick(core, torch.ones(64) * 0.3)
            col = core.moe_cortex.columns[0]
            expected_rate = core.life.xchem.glutamine_replenish_rate()
            for syn in (col.w_ff, col.w_rec, col.w_fb):
                self.assertAlmostEqual(syn.glutamine_rate, expected_rate)
            syn = col.w_ff
            syn.u_syn.fill_(0.5)
            syn.advance_time(dt=500.0, decay_weights=False,
                             plasticity_enabled=False, spend_resource=False)
            return syn.glutamine_rate, float(syn.u_syn.mean())

        low_rate, low_recovery = run(0.0)
        high_rate, high_recovery = run(2.0)

        self.assertLess(low_rate, high_rate)
        self.assertLess(low_recovery, high_recovery)

    def test_opioid_disinhibition_reaches_column_and_reduces_inhibitory_gain(self):
        def run(opioid_level):
            core = tiny_core()
            core.enable_integrated_organism(
                config=IntegrationConfig(volume_chemistry_enabled=True))
            if opioid_level is not None:
                core.life.xchem.l.enkephalin = opioid_level
                core.life.xchem.l.beta_endorphin = opioid_level
            core.life.tick(core, torch.ones(64) * 0.3)
            return core.moe_cortex.columns[0].last_phase1_stats

        baseline = run(None)
        opioid = run(2.0)
        self.assertGreaterEqual(baseline["opioid_disinhibition"], 0.0)
        self.assertGreater(opioid["opioid_disinhibition"], 0.9)
        self.assertLess(opioid["disinhibition_ei_scale"],
                        baseline["disinhibition_ei_scale"])

    def test_relay_upstream_unchanged(self):
        self.assertEqual(_run(False).life.last_relay_norm, _run(True).life.last_relay_norm)


class VolumeFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_no_ltp_field_distributed_to_columns(self):
        core = _run(True)
        for col in core.moe_cortex.columns:
            self.assertTrue(hasattr(col, "_no_ltp_field"))
            self.assertEqual(tuple(col._no_ltp_field.shape), (core.life.n_neurons,))
            self.assertGreaterEqual(float(col._no_ltp_field.min()), 0.0)
            self.assertLessEqual(float(col._no_ltp_field.max()), 1.0)

    def test_telemetry_exposes_agents_and_fields(self):
        core = _run(True)
        vt = core.life.telemetry(core)["volume_chemistry"]
        self.assertTrue(vt["enabled"])
        self.assertEqual(len(vt["agents"]), 22)
        for key in ("no_mean", "h2s_mean", "ecb_mean", "nmda_gain", "p_release_scale"):
            self.assertIn(key, vt)
        self.assertTrue(vt["field_consumers"]["volume_ecb"]["connected"])
        self.assertTrue(vt["field_consumers"]["volume_h2s"]["connected"])

    def test_ejection_is_causally_driven_by_ecb_and_h2s_is_routed(self):
        def run(ecb_level):
            core = tiny_core()
            core.enable_integrated_organism(
                config=IntegrationConfig(volume_chemistry_enabled=True))
            col = core.moe_cortex.columns[0]
            volume = core.life.volume
            volume.ecb_field[:32].fill_(ecb_level)
            volume.attract_dur[:32].fill_(200.0)
            col._last_s = torch.ones(1, 32)
            core.life._distribute_volume_fields(
                core, SimpleNamespace(active_expert_ids=[0]))
            before = col.w_rec.u_syn.clone()
            col.step(torch.ones(1, 64) * 0.1, torch.zeros(1, 32),
                     f_mod=0.0, vip_mod=0.0, learn=False)
            return col, before

        control, control_before = run(0.0)
        ecb, ecb_before = run(0.8)
        self.assertLess(float(control._vol_eject.max()), float(ecb._vol_eject.max()))
        self.assertGreater(float(ecb._vol_eject.max()), 0.0)
        self.assertTrue(bool((control.w_rec.u_syn <= control_before).all()))
        self.assertTrue(bool((ecb.w_rec.u_syn[:32] < control.w_rec.u_syn[:32]).any()))
        self.assertTrue(bool((ecb.w_rec.u_syn < ecb_before).any()))
        self.assertTrue(hasattr(ecb, "_vol_h2s"))
        self.assertFalse(hasattr(ecb, "_vol_ecb_field"))

    def test_h2s_field_reaches_live_bcm_metaplastic_threshold(self):
        def run(h2s_level):
            core = tiny_core()
            core.enable_integrated_organism(
                config=IntegrationConfig(volume_chemistry_enabled=True))
            col = core.moe_cortex.columns[0]
            col._vol_h2s = torch.full((col.zcfg.n_neurons,), h2s_level)
            col._mod_ctx = {
                "clock_tick": int(core.chemistry.tick),
                "learning_enabled": False,
                "ach": 0.5,
                "ne": 0.3,
                "p_rel": 1.0,
                "theta_ltp_shift": 0.0,
            }
            col.step(torch.ones(1, 64) * 0.1, torch.zeros(1, 32),
                     f_mod=0.0, vip_mod=0.0, learn=False,
                     dt=1.0)
            values = []
            for syn in (col.w_ff, col.w_rec, col.w_fb):
                value = syn.theta_m
                values.append(float(value.detach().mean().item()
                                     if torch.is_tensor(value)
                                     else value))
            return float(min(values))

        baseline = run(0.0)
        h2s = run(1.0)
        self.assertLess(h2s, baseline)

    def test_batch_state_shape_failure_does_not_partially_expand_fields(self):
        volume = VolumeTransmission(n=8)
        before = {name: getattr(volume, name).clone() for name in (
            "no", "h2s", "ecb_field", "attract_dur", "last_eject")}
        volume.last_eject = torch.zeros(3, 8)  # invalid late field for batch=2

        with pytest.raises(ValueError, match="cannot collapse or merge"):
            volume._match_batch_state(2, device=torch.device("cpu"), dtype=torch.float32)

        for name in ("no", "h2s", "ecb_field", "attract_dur"):
            assert getattr(volume, name).shape == before[name].shape
            torch.testing.assert_close(getattr(volume, name), before[name])

    def test_extreme_source_rejected_without_partial_state_mutation(self):
        volume = VolumeTransmission(n=8)
        before = {name: getattr(volume, name).clone() for name in (
            "no", "h2s", "ecb_field", "attract_dur", "last_eject")}
        ca = torch.full((1, 8), 1e38)
        spikes = torch.ones((1, 8))
        with pytest.raises(FloatingPointError, match="NO field"):
            volume.step(ca, spikes, dt_ms=1.0)
        for name, state in before.items():
            torch.testing.assert_close(getattr(volume, name), state)


if __name__ == "__main__":
    unittest.main()
