"""Тесты Единого спайкового коннектома Ziwago (Mode A ≡ Mode B, физика, анти-театр)."""
from __future__ import annotations

import torch

from docs.archive.connectome import ChemModulation, SpikingConnectome, make_preset
from docs.archive.connectome.corpus import GPT2Codec
from docs.archive.connectome.probes import (
    probe_causal_physics,
    probe_live_plasticity_and_sleep,
    probe_mode_equivalence,
    probe_role_order,
)
from ziwago.cortex.spiking_language import _update_projector


def _make_micro():
    torch.manual_seed(123)
    cfg = make_preset("micro")
    return SpikingConnectome(cfg)


def test_mode_a_equals_mode_b_exact():
    model = _make_micro()
    ids = [42, 100, 256, 7, 13, 999, 12, 300]
    res = probe_mode_equivalence(model, ids)
    assert res["passed"], f"Mode A != Mode B: {res}"
    assert res["max_abs_diff"] < 1e-4


def test_spikes_are_discrete_and_surrogate_grads_flow():
    model = _make_micro()
    model.train()
    x = torch.randint(0, 500, (2, 12))
    y = torch.randint(0, 500, (2, 12))
    logits, loss, stats = model.forward_sequence(x, targets=y, spike_sparsity_weight=0.01)
    assert logits.shape == (2, 12, model.cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert model.tok_emb.weight.grad is not None
    assert model.zones[0].pool.theta_base.grad is not None
    assert model.zones[-1].basal_proj.weight.grad is not None
    # Verify actual discrete spikes in Mode B
    st = model.init_state(1)
    _, st, _ = model.step_live(42, st)
    for spk in st.last_spikes:
        assert torch.equal(spk, spk.round()), "Spikes must be exact discrete integers"
        assert int(spk.abs().max().item()) <= model.cfg.burst_levels


def test_causal_physics_and_spike_ablation():
    model = _make_micro()
    codec = GPT2Codec()
    res = probe_causal_physics(model, codec)
    assert res["passed"], f"Causal physics failed: {res}"
    assert res["spike_ablation_rate"] == 0.0
    assert res["spike_ablation_kl"] > 1e-3


def test_role_order_not_bag_of_words():
    model = _make_micro()
    codec = GPT2Codec()
    res = probe_role_order(model, codec)
    assert res["passed"], f"Role order failed: {res}"


def test_live_plasticity_and_sleep_no_autograd():
    model = _make_micro()
    codec = GPT2Codec()
    res = probe_live_plasticity_and_sleep(model, codec)
    assert res["passed"], f"Live plasticity/sleep failed: {res}"
    assert res["after_teach_a"]["nll"] < res["before_a"]["nll"]
    assert res["specificity_ok"]
    assert res["recall_both_ok"]
    assert res["sleep_cycle_1"]["swr_replayed"] >= 1


def test_checkpoint_roundtrip_preserves_state(tmp_path):
    model = _make_micro()
    codec = GPT2Codec()
    model.teach_episode_live(codec.encode("Q?"), codec.encode(" A."), text="Q?", answer_text=" A.")
    path = tmp_path / "conn.pt"
    torch.save(model.export_checkpoint(codec.sha256), path)
    loaded = SpikingConnectome.from_checkpoint(torch.load(path, map_location="cpu", weights_only=True))
    assert len(loaded.ca3) == 1
    assert len(loaded._online_token_deltas) > 0
    eq = probe_mode_equivalence(loaded, [5, 6, 7, 8])
    assert eq["passed"]


def test_sll_rmsprop_prevents_norm_blowup():
    w = torch.zeros(16, 4)
    x = torch.ones(16)
    rms = torch.zeros(4)
    for _ in range(50):
        e = torch.tensor([-0.1, 0.9, -0.4, -0.4])
        _update_projector(w, x, e, 0.1, optimizer="rmsprop", weight_decay=0.01, rms_state=rms)
    norms = w.norm(dim=0)
    assert torch.isfinite(w).all()
    assert float(norms.max() / norms.min().clamp(min=1e-6)) < 2.5


def test_selective_sws_protects_tagged_and_prunes_untagged_noise():
    model = _make_micro()
    codec = GPT2Codec()
    model.teach_episode_live(
        codec.encode("Which vials does unit 1 use?"),
        codec.encode(" red."),
        text="Which vials does unit 1 use?",
        answer_text=" red.",
        lr=0.8,
        salience=1.0,
        tagged=True,
        timestamp=1,
    )
    # Untagged weak noise on a distinct prompt (no CA3 episode)
    model.teach_episode_live(
        codec.encode("Random hallway static ping"),
        codec.encode(" buzz."),
        text="Random hallway static ping",
        answer_text=" buzz.",
        lr=0.05,
        store_ca3=False,
        salience=0.1,
        tagged=False,
        timestamp=2,
    )
    before_n = len(model._dg_synapses)
    rep = model.sleep_consolidate(
        codec.encode, current_ado=0.4, swr_ado_threshold=0.05,
        sws_mode="selective", noise_downscale=0.3, prune_threshold=0.35,
    )
    assert rep["sws_mode"] == "selective"
    assert rep["sws_protected_synapses"] >= 1
    assert rep["sws_dg_pruned"] >= 1
    assert len(model._dg_synapses) < before_n


def test_chem_augment_label_smoothing_keeps_sparsity_loss():
    model = _make_micro()
    model.train()
    x = torch.randint(0, 500, (2, 10))
    y = torch.randint(0, 500, (2, 10))
    chem = ChemModulation(ach=1.1, ne=1.4, atp=0.85, ado=0.15)
    _, loss_no_met, stats0 = model.forward_sequence(x, chem=chem, targets=y, spike_sparsity_weight=0.0, label_smoothing=0.05)
    _, loss_with_met, stats1 = model.forward_sequence(x, chem=chem, targets=y, spike_sparsity_weight=0.2, label_smoothing=0.05)
    assert loss_no_met is not None and loss_with_met is not None
    assert float(loss_with_met.item()) > float(loss_no_met.item())
    assert stats1["_ce_loss"]["value"] > 0.0
    loss_with_met.backward()
    assert model.tok_emb.weight.grad is not None
    assert torch.isfinite(model.tok_emb.weight.grad).all()
    assert stats0["_ce_loss"]["value"] > 0.0


def test_sleep_stress_reports_split_noise_metrics():
    from docs.archive.connectome.probes import probe_sleep_stress

    model = _make_micro()
    codec = GPT2Codec()
    res = probe_sleep_stress(model, codec, n_facts=4, n_noise=3)
    sel = res["results"]["selective_sws"]
    assert "noise_leaks" in sel
    assert "independent_noise_leaks" in sel
    assert sel["independent_noise_checked"] == 3
    assert "sws_dg_pruned_total" in sel
    assert sel["sws_dg_pruned_total"] >= 0


def test_ne_snr_modulates_sparsity_and_preserves_mode_equivalence():
    model = _make_micro()
    model.eval()
    ids = [15, 42, 77, 108, 256, 300, 19, 64]
    low = ChemModulation(ach=0.7, ne=0.0, ht=0.3, atp=1.0, ado=0.0)
    high = ChemModulation(ach=0.7, ne=1.8, ht=0.3, atp=1.0, ado=0.0)
    xb = torch.tensor([ids], dtype=torch.long)
    la_lo, _, zs_lo = model.forward_sequence(xb, chem=low)
    la_hi, _, zs_hi = model.forward_sequence(xb, chem=high)
    st_hi = model.init_state(1, chem=high)
    lb_hi = []
    for tid in ids:
        lg, st_hi, _ = model.step_live(tid, st_hi, chem=high, use_ca3=False, allow_deliberation=False)
        lb_hi.append(lg)
    lb_hi_t = torch.stack(lb_hi, dim=1)
    assert float((la_hi - lb_hi_t).abs().max().item()) < 1e-4
    r_lo = sum(zs_lo[z.spec.name]["active_frac"] for z in model.zones) / len(model.zones)
    r_hi = sum(zs_hi[z.spec.name]["active_frac"] for z in model.zones) / len(model.zones)
    assert r_hi < r_lo, f"High NE should sharpen/sparsify firing rate: low={r_lo}, high={r_hi}"
    assert float((la_hi - la_lo).abs().max().item()) > 1e-3


def test_adaptive_ne_is_causal_bounded_and_chains_through_state():
    """Адаптивный тонический LC-NE: NE следующего тика = f(EMA энтропии), строго причинно."""
    model = _make_micro()
    model.eval()
    ids = [11, 42, 77, 108, 256, 300, 19, 64, 5, 90]
    base = ChemModulation(ach=0.7, ne=0.3, ht=0.3, atp=1.0, ado=0.0)

    def run(seq):
        st = model.init_state(1, chem=base)
        ne_used, ne_next = [], []
        for tid in seq:
            _, st, info = model.step_live(tid, st, chem=None, adaptive_ne=True)
            ne_used.append(info["ne_used"])
            ne_next.append(info["ne_next"])
            assert model.cfg.adaptive_ne_min - 1e-9 <= info["ne_next"] <= model.cfg.adaptive_ne_max + 1e-9
        return st, ne_used, ne_next

    st_full, used_full, next_full = run(ids)
    # NE i-го тика — ровно тот, что контроллер записал на предыдущем тике.
    assert used_full[0] == base.ne
    for i in range(1, len(ids)):
        assert abs(used_full[i] - next_full[i - 1]) < 1e-9
    # Причинность: NE префикса не зависит от будущих токенов.
    _, used_pref, _ = run(ids[:5])
    assert all(abs(a - b) < 1e-9 for a, b in zip(used_pref, used_full[:5]))
    assert st_full.ne_ema >= 0.0

    # Без флага поведения NE не меняется (контракт Mode A ≡ Mode B не затронут).
    st_off = model.init_state(1, chem=base)
    _, st_off, info_off = model.step_live(ids[0], st_off, chem=base, adaptive_ne=False)
    assert info_off["ne_next"] == base.ne and st_off.chem.ne == base.ne


def test_generate_live_adaptive_ne_meta_and_range():
    model = _make_micro()
    model.eval()
    base = ChemModulation(ach=0.7, ne=0.3, ht=0.3, atp=1.0, ado=0.0)
    ids, meta = model.generate_live(
        [11, 42, 77, 108], max_new_tokens=5, temperature=0.0, chem=base, adaptive_ne=True,
    )
    assert meta["adaptive_ne"] is True
    assert model.cfg.adaptive_ne_min <= meta["mean_ne"] <= model.cfg.adaptive_ne_max
    assert model.cfg.adaptive_ne_min <= meta["final_ne"] <= model.cfg.adaptive_ne_max
    assert meta["final_ne_ema"] >= 0.0
    assert len(ids) <= 5


def test_dg_merge_threshold_separates_close_keys():
    """Порог слияния DG-синапсов уважается: строгий порог не сливает близкие ключи."""
    from docs.archive.connectome.config import ChemModulation as CM

    model = _make_micro()
    model.eval()
    st = model.init_state(1, chem=CM(ach=0.7, ne=0.3, ht=0.3))
    for tid in (11, 42, 77):
        _, st, _ = model.step_live(tid, st)
    n0 = len(model._dg_synapses)
    model.learn_online_token(st, 108, lr=0.5, mode="dg_fast", salience=1.0, tagged=True)
    assert len(model._dg_synapses) == n0 + 1
    first_key = model._dg_synapses[0]["key"]
    # Тот же спайковый растр с порогом слияния 0.968 → апдейт существующего синапса
    model.learn_online_token(st, 109, lr=0.5, mode="dg_fast", salience=1.0, tagged=True)
    assert len(model._dg_synapses) == n0 + 1
    # Строгий порог 1.01 → слияние невозможно, создаётся новый синапс
    from dataclasses import replace
    model.cfg = replace(model.cfg, dg_merge_threshold=1.01)
    model.learn_online_token(st, 110, lr=0.5, mode="dg_fast", salience=1.0, tagged=True)
    assert len(model._dg_synapses) == n0 + 2
    assert model._dg_synapses[0]["key"] is not None and first_key is not None





def test_tagged_dg_synapse_survives_untagged_conflict_in_legacy_path():
    """Помеченный аттрактор DG не перетирается непомеченным шумом и в legacy-пути чтения."""
    cfg = make_preset("micro")
    cfg.spike_only = False
    torch.manual_seed(123)
    model = SpikingConnectome(cfg).eval()
    st = model.init_state(1, chem=ChemModulation(ach=0.7, ne=0.3, ht=0.3))
    for tid in (11, 42, 77):
        _, st, _ = model.step_live(tid, st)
    model.learn_online_token(st, 108, lr=0.85, mode="dg_fast", salience=1.0, tagged=True)
    assert len(model._dg_synapses) == 1
    w_before = dict(model._dg_synapses[0]["weights"])
    n_deltas = len(model._online_token_deltas)
    rec = model.learn_online_token(st, 5, lr=0.65, mode="dg_fast", salience=0.2, tagged=False)
    assert rec.get("protected_dg_conflict") == 1.0 and rec["updated"] == 0.0
    assert model._dg_synapses[0]["weights"] == w_before
    assert len(model._dg_synapses) == 1
    assert len(model._online_token_deltas) == n_deltas
