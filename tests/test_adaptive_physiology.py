"""Opt-in local rules. No production checkpoint, token oracle or GPU required."""
from dataclasses import replace
from types import SimpleNamespace
import copy
import math
import random

import numpy as np
import pytest
import torch

from test_v19_spiking_language import tiny_core
from test_scco_integration import reduced
from ziwago.app.data import TokenizedDialogPair
from ziwago.chemistry.volume import VolumeTransmission
from ziwago.config import USSynapseCfg
from ziwago.core.dendrite import DendriticTree
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree, load_runtime_tree
from ziwago.organism.adaptive import remember_mesh_yield, route_adjustment
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.scco.replay_qualification import select_capture

OPTIONS = ("delayed_reward_enabled", "energy_routing_enabled", "role_contrast_enabled",
           "compact_volume_sources_enabled", "fragile_replay_enabled")
FIELDS = ("no", "h2s", "ecb_field", "attract_dur", "last_eject")


@pytest.fixture(autouse=True)
def isolate_fixture_rng():
    # The small native factories seed all three generators. A later test
    # must see exactly its original stream, even after a failed assertion.
    py, numpy, threads = random.getstate(), np.random.get_state(), torch.get_num_threads()
    with torch.random.fork_rng():
        try:
            yield
        finally:
            random.setstate(py)
            np.random.set_state(numpy)
            torch.set_num_threads(threads)


def make_core(**cfg):
    random.seed(19)
    torch.manual_seed(19)
    np.random.seed(19)
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(**cfg))
    # tiny_core bypasses the production constructor.
    core._neuromod_reference = core._raw_neuromod_gains()
    return core


def credit(core):
    x = torch.randn(64)
    core.life.training_active = True
    out = core.life.tick(core, x)
    core.life.record_credit(core, x, out, 0.5)
    return out


def fingerprint(c):
    return data_sha256(c.export_runtime_state())


@pytest.mark.parametrize("name", OPTIONS)
def test_config_strict_legacy_roundtrip(name):
    with pytest.raises(ValueError, match=name):
        IntegrationConfig(**{name: 1})
    base = IntegrationConfig()
    enabled = replace(base, **{name: True})
    assert name not in vars(base)
    assert getattr(load_runtime_tree(copy.deepcopy(base), export_runtime_tree(enabled)), name)
    restored = load_runtime_tree(enabled, export_runtime_tree(base))
    assert not getattr(restored, name) and vars(base) == vars(restored)


def test_native_wave_aligned_credit_and_exact_restore():
    c = make_core(**dict.fromkeys(OPTIONS, True))
    pairs = [TokenizedDialogPair("lab", [i, j], [i, j]) for i, j in ((1, 3), (3, 1))]
    report = c.train_wave_with_neuromodulator_reward(pairs)
    records = [s["token_credit_receipts"] for s in report["pair_training_statuses"]]
    for pair in records:
        for record in pair:
            assert ("adaptive_credit" in record) == (record["loss_status"] == "scored")
    a, b = [p[0]["adaptive_credit"] for p in records]
    assert a["tick"] < b["tick"] and a["pair_open"] and b["reward_open"]
    assert a["frame_count"] == b["frame_count"] == 4
    snapshot = c.export_runtime_state()
    before = fingerprint(c)
    old_alpha = [col.dendrite.alpha.clone() for col in c.moe_cortex.columns]
    pair = c.life.learn_role_pair(c, a["tick"], b["tick"])
    assert pair["applied"]
    for cid, zone in pair["zones"].items():
        assert zone["aligned_frames"] == 4
        assert zone["gap_after"] >= zone["gap_before"]
        assert zone["changed_rows"] > 0 and 0 < zone["max_delta"] <= 0.010001
        assert not torch.equal(old_alpha[cid], c.moe_cortex.columns[cid].dendrite.alpha)
    result = c.life.settle_delayed_reward(c, a["tick"], 0.5)
    assert result["chemistry"]["da_phasic_delta"] > 0
    assert result["priority_after"] > result["priority_before"]
    with pytest.raises(ValueError, match="consumed"):
        c.life.learn_role_pair(c, b["tick"], a["tick"])
    c.load_runtime_state(snapshot, remove_missing_attributes=True)
    assert before == fingerprint(c)
    assert c.life.learn_role_pair(c, b["tick"], a["tick"])["zones"] == pair["zones"]
    assert c.life.settle_delayed_reward(c, a["tick"], 0.5) == result


def test_training_scope_does_not_open_dendritic_credit():
    c = make_core(role_contrast_enabled=True, delayed_reward_enabled=True)
    c.train_wave_with_neuromodulator_reward(
        [TokenizedDialogPair("lab", [1, 3], [1, 2])],
        training_modules=["spiking", "hippocampus"])
    assert c.life.replay
    for item in c.life.replay:
        e = item["exposure"]
        assert not e["pair_open"] and e["reward_open"]
        assert not any(z["drives"] for z in e["zones"].values())


def test_reward_address_transaction_eviction_and_response(monkeypatch):
    c = make_core(delayed_reward_enabled=True, replay_capacity=2)
    first = credit(c)
    with pytest.raises(ValueError, match="duplicate"):
        c.life.record_credit(c, torch.ones(64), first, 0.2)
    credit(c)
    before = fingerprint(c)
    for tick, rpe in ((True, 1), (2, 1), (1, math.nan), (1, True), (1, 2)):
        with pytest.raises(ValueError):
            c.life.settle_delayed_reward(c, tick, rpe)
    with monkeypatch.context() as m:
        def reject(_):
            raise ValueError("refused")
        m.setattr(c.chemistry, "reward", reject)
        with pytest.raises(ValueError, match="refused"):
            c.life.settle_delayed_reward(c, 1, -1.0)
    assert before == fingerprint(c)
    untouched = c.life.replay[1]["priority"]
    result = c.life.settle_delayed_reward(c, 1, -1.0)
    assert result["trace"] == pytest.approx(math.exp(1 - 1/64) / 64)
    assert result["chemistry"]["da_phasic_delta"] < 0 < result["chemistry"]["ht_delta"]
    assert result["priority_after"] < result["priority_before"]
    assert c.life.replay[1]["priority"] == untouched
    result["chemistry"]["rpe"] = 100
    assert c.life.replay[0]["exposure"]["delayed_reward"]["chemistry"]["rpe"] < 0
    with pytest.raises(ValueError, match="consumed"):
        c.life.settle_delayed_reward(c, 1, 1.0)
    credit(c)
    with pytest.raises(ValueError, match="expired"):
        c.life.settle_delayed_reward(c, 1, 1.0)


def test_no_credit_for_closed_learning_ablation_sleep_or_evaluation():
    c = make_core(delayed_reward_enabled=True, role_contrast_enabled=True)
    credit(c)
    credit(c)
    for owner, name, blocked in ((c, "learning_enabled", False), (c.life, "learning_enabled", False),
                                 (c, "_evaluation_depth", 1), (c, "chemistry_actuation_enabled", False)):
        old = getattr(owner, name)
        setattr(owner, name, blocked)
        with pytest.raises(ValueError):
            c.life.settle_delayed_reward(c, 1, 0.5)
        setattr(owner, name, old)
    c.chemistry.request_sleep()
    with pytest.raises(ValueError):
        c.life.learn_role_pair(c, 1, 2)
    with pytest.raises(ValueError):
        c.life.settle_delayed_reward(c, 1, 0.5)


def test_branch_compression_is_local_and_late_error_is_atomic():
    c = make_core(role_contrast_enabled=True)
    credit(c)
    credit(c)
    a, b = [item["exposure"]["zones"] for item in c.life.replay]
    assert a[0]["drives"][0].shape == (1, 7)
    assert b[0]["drives"][0].shape == (32, 7)
    cached = a[0]["drives"][0].clone()
    c.moe_cortex.columns[0].dendrite._last_branch_act.zero_()
    assert torch.equal(a[0]["drives"][0], cached)
    b[1]["drives"][0][0, 0] = math.nan
    before = fingerprint(c)
    with pytest.raises(ValueError, match="branch evidence"):
        c.life.learn_role_pair(c, 1, 2)
    assert before == fingerprint(c)
    c.chemistry.zone_atp[1] = 0.0
    report = c.life.learn_role_pair(c, 1, 2)
    assert report["applied"] and report["skipped"] == {1: "energy_floor"}


def test_temporal_contrast_does_not_collapse_opposing_phases():
    tree = DendriticTree(4, 8)
    x = torch.tensor([[2., 1., 0., 0., 0., 0., 0.]])
    y = torch.zeros_like(x)
    old = tree.alpha.clone()
    assert tree.plan_role_contrast([(x, x, 0.5)]) is None
    assert tree.plan_role_contrast([(x, x + 1, 0.5)]) is None
    candidate, report = tree.plan_role_contrast([(x, y, 0.5), (y, x, 0.5)])
    assert report["gap_after"] > report["gap_before"]
    assert torch.equal(old, tree.alpha) and not torch.equal(old, candidate)
    tree.alpha.fill_(1)
    assert tree.plan_role_contrast([(x, y, 0.5)]) is None


def test_energy_uses_final_source_not_recurrent_or_provisional_winner():
    c = make_core(energy_routing_enabled=True)
    out = c.life.tick(c, torch.ones(64))
    frame, = out.zone_event_frames
    sources = torch.full((1, 32), -2)
    sources[0, :12] = 1
    sources[0, 12] = -1
    out.zone_event_frames = (replace(frame, mesh_final_source=sources,
                                     mesh_winner_zones=torch.zeros_like(sources)),)
    report = {"status": "applied"}
    remember_mesh_yield(c.life, out, c.chemistry, [0., 0.5], report)
    assert report["final_sites"] == [0, 12]
    assert c.life._last_mesh_yield["value"].tolist() == [0., 0.25]
    c.life.tick(c, torch.ones(64), route_lock_ids=[0, 1])
    assert c.life.last_tick["energy_routing"]["status"] == "locked"
    c.chemistry_actuation_enabled = False
    c.life.tick(c, torch.ones(64))
    assert c.life.last_tick["energy_routing"]["status"] == "ablation"
    assert not hasattr(c.life, "_last_mesh_yield")


def test_fixed_weights_energy_changes_actual_router_and_preserves_budget():
    c = reduced(381, zones=4)
    c.life.cfg.energy_routing_enabled = True
    # With identical baseline logits, only measured energy differentiates zones.
    for depleted in (0, 1):
        c.moe_cortex._last_active_ids = []
        chem = c.chemistry
        chem.zone_atp.fill_(1.)
        chem.zone_atp[depleted] = 0.01
        bias, _ = route_adjustment(c.life, chem, True, False)
        ids, _ = c.moe_cortex.route_top_k_columns(torch.zeros(1, 64), k=3, routing_bias=bias)
        assert len(ids) == 3 and depleted not in ids
        assert bias.abs().max() <= 0.15


@pytest.mark.parametrize("dtype,fp32", [(torch.float32, False), (torch.float64, False),
                                        (torch.float16, True), (torch.bfloat16, True),
                                        (torch.bfloat16, False), (torch.float16, False)])
@pytest.mark.parametrize("packed", [False, True])
def test_compact_sources_exact_ejection_decay_cross_zone_diffusion(dtype, fp32, packed, monkeypatch):
    monkeypatch.setattr(VolumeTransmission, "_use_packed_checks", staticmethod(lambda _: packed))
    dense = VolumeTransmission(128)
    dense.h2s.fill_(0.6)
    dense.ecb_field.fill_(0.4)
    dense.attract_dur.fill_(200)
    compact = copy.deepcopy(dense)
    gen = torch.Generator().manual_seed(7)
    for i, ids in enumerate(((2, 0), (3,), (0, 3, 1), (2, 1), (0,))):
        ca = torch.rand((2, len(ids), 32), generator=gen, dtype=dtype)
        sp = torch.rand_like(ca)
        ca[:, 0, 0] = 1.0
        ca[:, 0, 2] = sp[:, 0, 2] = 1e-6
        sp[:, 0, 3] = 1.
        if i == 2:
            ca.zero_()
            sp.zero_()
        full_ca = ca.new_zeros(2, 4, 32)
        full_sp = sp.new_zeros(2, 4, 32)
        full_ca[:, ids] = ca
        full_sp[:, ids] = sp
        dense.step(full_ca.flatten(1), full_sp.flatten(1), fp32_accumulation=fp32)
        compact.step(ca.flatten(1), sp.flatten(1), fp32_accumulation=fp32, source_zones=ids)
        for key in FIELDS:
            a, b = getattr(dense, key), getattr(compact, key)
            assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8)), key
        if not i:
            assert compact.no[0, 63] > 0  # NO crosses into an inactive physical neighbour.
            assert compact.last_eject[0, 67] > 0
            assert compact.attract_dur[0, 63] == 0
            if fp32 or dtype in (torch.float32, torch.float64):
                assert compact.h2s[0, 63] < 0.6
            else:
                assert compact.h2s[0, 63] == torch.tensor(0.6, dtype=dtype)


@pytest.mark.parametrize("ids", [(0, 0), (False, 1), (0, 2), (-1, 0), (), (0, 1, 2)])
def test_bad_compact_layout_preserves_state(ids):
    v = VolumeTransmission(64)
    ca = torch.ones(1, 64)
    old = [getattr(v, k) for k in FIELDS]
    with pytest.raises(ValueError):
        v.step(ca, ca, source_zones=ids)
    assert all(getattr(v, k) is a for k, a in zip(FIELDS, old))


def test_native_compact_path_matches_dense_and_skips_stale_zones():
    def run(compact):
        c = reduced(381, zones=4)
        c.life.cfg.compact_volume_sources_enabled = compact
        observations = []
        for ids in ([0, 1], [1, 3], [3, 2], [2, 0]):
            o = c.life.tick(c, torch.randn(64), route_lock_ids=ids)
            if compact:
                assert c.life.last_tick["volume_source_sites"] == 2 * 64
            observations.append([o.combined_spikes.clone()] +
                                [getattr(c.life.volume, k).clone() for k in FIELDS])
        return observations
    for a, b in zip(run(False), run(True)):
        assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("sign", ("exc", "inh"))
def test_fragility_reranks_only_capturable_contacts_as_read_only_preview(sign):
    syn = GenesisSynapse(3, 2, USSynapseCfg(density=1., sign=sign))
    polarity = 1. if sign == "exc" else -1.
    syn.tag.fill_(1)
    syn.w_slow[:] = polarity * torch.tensor([0.6, 0.01, 0.1])
    syn.w_fast[:] = polarity * torch.tensor([0.1, 0.2, 0.0])
    cols = [SimpleNamespace(w_ff=syn)]
    queue = [dict(priority=p, columns=[dict(id=0, pre=torch.eye(3)[i])])
             for i, p in enumerate((1.1, 1., 9.))]
    before = [t.clone() for t in (syn.w_slow, syn.w_fast, syn.tag)]
    assert select_capture(cols, queue, 0.1)[0] == 0
    idx, report = select_capture(cols, queue, 0.1, fragile=True)
    assert idx == 1 and report["synapse_checks"] == 1 and report["records_checked"] == 3
    assert report["fragility_sum"] == pytest.approx(0.2 / 0.21, abs=1e-6)
    assert all(torch.equal(a, b) for a, b in zip(before, (syn.w_slow, syn.w_fast, syn.tag)))
    syn.learning_enabled = False
    assert select_capture(cols, queue, 0.1, fragile=True)[0] is None


def test_native_sleep_uses_fragility_and_keeps_untransferable_queue():
    c = reduced(2503)
    life = c.life
    life.cfg.fragile_replay_enabled = True
    life.sleep_report = {}
    cue = torch.ones(64)
    out = life.tick(c, cue)
    life.record_credit(c, cue, out, 1.0)
    for col in c.moe_cortex.columns:
        col.w_ff.tag.copy_(col.w_ff.mask)
        col.w_ff.w_fast.zero_()
    c.chemistry.request_sleep()
    life.last_replay_ms = life.last_replay_scan_ms = -1000.
    life.tick(c, torch.zeros(64))
    assert life.replay_events == 0 and len(life.replay) == 1
    for col in c.moe_cortex.columns:
        col.w_ff.w_fast.copy_(col.w_ff.mask.float() * .1)
    life.last_replay_scan_ms = -1000.
    life.tick(c, torch.zeros(64))
    stats = life.sleep_report["cortical_replay_qualification"]
    assert stats["fragile_selections"] == 1 and stats["fragility_sum"] > 0
    assert stats["empty_scans"] == 1 and life.replay_events == 1 and not life.replay
    assert life.replay_synapses > 0
