"""CAM-Dynamics D12: exact provenance admission, detached budget controls."""
from dataclasses import replace
from fractions import Fraction
import json
import math
import random

import pytest

from tools.probes.cam_research.cam_replay import (
    Chronology, ReplayEpisode, allocate_shadow_plasticity, audit_attested_chains,
    native_chronology_audit, plan_replay, shadow_ei_credit,
)


def record(identity, step, tick, prev, *, source="a", trajectory="chain", family="train-A",
           cost=1.0, gain=1.0, rare=False, retention=0.0):
    score = {} if gain is None else dict(gain=gain, need=1.0, score_split="dev",
                                        score_source_sha256="f" * 64, score_family_id="dev-Z")
    return ReplayEpisode(identity, family, Chronology(source * 64, trajectory, step, tick, prev),
                         cost, rare=rare, retention_risk=retention, **score)


def chain(n=4, **kwargs):
    return [record(str(i), i, i + 10, i + 9 if i else None, **kwargs) for i in range(n)]


def no_reserve(rows, **kwargs):
    return plan_replay(rows, rare_reserve_fraction=0.0, exploration_fraction=0.0,
                       now_tick=50, **kwargs)


def test_attested_chain_ignores_storage_order_and_never_bridges_missing_rows():
    a, b, _, d = chain()
    e = record("other", 0, 10, None, source="b")
    x = audit_attested_chains([d, e, b, a])
    assert x["eligible_forward_transitions"] == [["0", "1"]]
    assert x["eligible_transition_count"] == 1
    assert x["attested_chains"] == [["0", "1"], ["3"], ["other"]]
    plan = no_reserve([d, e, b, a], budget=4, direction="reverse", strategy="uniform")
    assert plan["selected_episode_count"] == 4
    assert all(pair == ["1", "0"] for pair in plan["selected_transitions"])
    assert set(tuple(p) for p in plan["selected_transitions"]) <= {("1", "0")}


def test_conflicting_lineage_and_duplicate_step_quarantine_only_owners():
    a, b = chain(2)
    bad = record("bad", 2, 20, 17)  # previous step actually ticks at 11
    duplicate = replace(a, episode_id="a-duplicate")
    isolated = record("unrelated", 0, 20, None, source="b")
    unknown = ReplayEpisode("unknown", "train-X", None, 1.0)
    x = audit_attested_chains([a, b, bad, isolated, unknown])
    assert x["eligible_transition_count"] == 0
    assert x["exclusions"] == {"0": "contradictory_lineage", "1": "contradictory_lineage",
                               "bad": "contradictory_lineage", "unknown": "unknown_chronology"}
    assert x["chronology_conflicts"][0]["reasons"] == ["conflicting_step_tick"]
    y = audit_attested_chains([a, b, duplicate, isolated])
    assert y["exclusions"] == {"0": "ambiguous_step_owner", "a-duplicate": "ambiguous_step_owner"}
    assert y["attested_chains"] == [["1"], ["unrelated"]]
    with pytest.raises(ValueError, match="duplicate episode_id"):
        audit_attested_chains([a, a])


@pytest.mark.parametrize("bad", [record("origin", 2, 1, 0), record("spacing", 5, 14, 13)])
def test_joint_integer_tick_feasibility(bad):
    rows = chain(2) + [bad]
    x = audit_attested_chains(rows)
    assert x["eligible_transition_count"] == 0
    assert x["eligible_episode_count"] == 0
    assert x["chronology_conflicts"]


def test_strict_split_identity_and_future_rejections():
    a = chain(1)[0]
    with pytest.raises(ValueError, match="train-owned"):
        replace(a, split="reserve")
    with pytest.raises(ValueError, match="train/dev"):
        replace(a, score_split="test")
    with pytest.raises(ValueError, match="distinct"):
        replace(a, score_family_id=a.family_id)
    with pytest.raises(ValueError, match="overlap"):
        audit_attested_chains([a, replace(a, episode_id="second", family_id="dev-Z",
                                          score_family_id="new-dev")])
    for forbidden in [a.family_id, a.score_family_id]:
        with pytest.raises(ValueError, match="heldout"):
            audit_attested_chains([a], forbidden_families=(forbidden,))
    with pytest.raises(ValueError, match="future"):
        plan_replay([a], budget=1, now_tick=0)
    with pytest.raises(ValueError, match="SHA-256"):
        Chronology("not-a-digest", "chain", 0, 1, None)
    with pytest.raises(ValueError, match="int64"):
        Chronology("a" * 64, "chain", True, 1, None)
    with pytest.raises(ValueError):
        Chronology.from_record({"tick": 2})


def test_deterministic_planning_exact_budget_and_no_global_rng():
    rows = chain(5, cost=0.1)
    random.seed(5)
    before = random.getstate()
    a = no_reserve(rows, budget=0.3, strategy="uniform", seed=4)
    b = no_reserve(list(reversed(rows)), budget=0.3, strategy="uniform", seed=4)
    assert a == b
    assert random.getstate() == before
    assert a["selected_episode_count"] == 2  # 3 binary64 0.1 > binary64 0.3
    assert a["budget_respected_exactly"]
    receipt = a["exact_budget_receipt"]
    assert Fraction(receipt["spent"]) <= Fraction(receipt["budget"])
    assert Fraction(receipt["spent"]) + Fraction(receipt["remaining"]) == Fraction(receipt["budget"])
    assert len({i for w in a["windows"] for i in w["episode_ids"]}) == a["selected_episode_count"]
    assert a["native_scheduler_activated"] is False
    json.dumps(a, allow_nan=False)


def test_full_window_admits_only_actual_edges_and_explicit_costs():
    plan = no_reserve(chain(4), budget=7, strategy="uniform", transition_cost=1,
                      max_window=4, direction="reverse", seed=7)
    assert plan["eligible_transition_count"] == 3
    assert plan["selected_transition_count"] == sum(len(w["episode_ids"]) - 1 for w in plan["windows"])
    assert plan["spent"] == plan["selected_episode_count"] + plan["selected_transition_count"]
    assert set(tuple(p) for p in plan["selected_transitions"]) <= {("1", "0"), ("2", "1"), ("3", "2")}
    assert plan["selected_episode_count"] == 4
    assert plan["known_expected_gain_sum"] == 4


def test_unknown_is_not_zero_and_rare_reserve_overshoots_indivisible_target():
    rare = record("rare", 0, 12, None, trajectory="rare", rare=True, cost=2.0, gain=None)
    unknown = record("unknown", 0, 12, None, trajectory="unknown", gain=None)
    high = record("high", 0, 12, None, trajectory="high", gain=5.0)
    negative = record("negative", 0, 12, None, trajectory="negative", gain=-5.0)
    plan = plan_replay([rare, unknown, high, negative], budget=4, now_tick=15,
                       rare_reserve_fraction=0.1, exploration_fraction=0.0,
                       diversity_weight=0.0)
    assert plan["windows"][0]["phase"] == "rare_reserve"
    assert plan["windows"][0]["episode_ids"] == ["rare"]
    assert plan["windows"][0]["utility"] is None
    assert plan["rare_target_reached"] and plan["rare_event_cost_selected"] == 2
    assert plan["selected_unknown_utility_count"] == 1
    assert plan["eligible_unknown_utility_count"] == 2
    assert plan["unselected_eligible_episode_ids"] == ["negative", "unknown"]
    assert plan["selected_transition_count"] == 0
    assert plan["known_expected_gain_sum"] == 5


def test_exploration_and_reserved_rare_are_separate_and_unreachable_reported():
    rows = chain(2, gain=None)
    plan = plan_replay(rows, budget=4, now_tick=50, rare_reserve_fraction=0.8,
                       exploration_fraction=0.2, strategy="utility")
    assert not plan["rare_target_reached"]
    assert plan["selected_episode_count"] == 0  # .8 exploration cannot buy cost 1
    another = plan_replay(rows, budget=4, now_tick=50, rare_reserve_fraction=0.5,
                          exploration_fraction=0.5, strategy="utility", max_window=2)
    assert another["exploration_cost_selected"] <= another["exploration_target"]
    assert another["selected_unknown_utility_count"] == 2
    assert all(w["phase"] == "exploration" for w in another["windows"])
    assert another["known_expected_gain_sum"] == 0


def test_utility_vs_recency_controls_and_diversity():
    older = record("old", 0, 1, None, trajectory="old", gain=10.0)
    newer = record("new", 0, 49, None, trajectory="new", gain=1.0)
    assert no_reserve([older, newer], budget=1, strategy="utility")["windows"][0]["episode_ids"] == ["old"]
    assert no_reserve([older, newer], budget=1, strategy="recency")["windows"][0]["episode_ids"] == ["new"]
    # With equal scores and separate singleton chains, a large diversity bonus
    # chooses an unseen group over another already selected family.
    a = record("A", 0, 1, None, trajectory="A", family="family-a")
    b = record("B", 0, 1, None, trajectory="B", family="family-a")
    c = record("C", 0, 1, None, trajectory="C", family="family-c")
    plan = no_reserve([a, b, c], budget=2, diversity_weight=5.0)
    assert [w["episode_ids"] for w in plan["windows"]] == [["A"], ["C"]]


def test_preflight_invalid_numeric_values_and_controls():
    a = chain(1)[0]
    with pytest.raises(ValueError):
        replace(a, cost=math.nan)
    with pytest.raises(ValueError):
        replace(a, gain=math.inf)
    with pytest.raises(ValueError):
        no_reserve([a], budget=math.inf)
    with pytest.raises(ValueError):
        no_reserve([a], budget=1, max_window=True)
    with pytest.raises(ValueError):
        no_reserve([a], budget=1, transition_cost=-1)
    with pytest.raises(ValueError):
        plan_replay([a], budget=1, now_tick=10, rare_reserve_fraction=.7, exploration_fraction=.7)
    with pytest.raises(ValueError):
        no_reserve([replace(a, gain=1e308)], budget=1, retention_weight=1e308,
                   diversity_weight=1e308)


def test_ei_shadow_protected_missing_and_observed_zero_separate():
    out = shadow_ei_credit([1.0, 0.0, 3.0, 8.0], [.5, 0.0, 4.0, 2.0],
                           [2.0, 0.0, 1.0, None], [1.0, 0.0, 2.0, None],
                           observed=[True, True, True, False], protected=[False, False, True, False])
    assert out["observed_count"] == 3 and out["unobserved_count"] == 1
    assert out["rows"][0]["predicted_net_drive_delta"] == 1.5
    assert out["rows"][1]["predicted_net_drive_delta"] == 0
    assert out["rows"][2]["status"] == "protected"
    assert out["rows"][3]["predicted_net_drive_delta"] is None
    assert out["predicted_net_drive_delta_sum"] == 1.5
    assert not out["weights_written"]
    missing = shadow_ei_credit([0], [0], [None], [None], observed=[False], protected=[False])
    assert missing["predicted_net_drive_delta_sum"] is None
    with pytest.raises(ValueError):
        shadow_ei_credit([0], [0], [None], [0], observed=[True], protected=[False])
    with pytest.raises(ValueError):
        shadow_ei_credit([math.nan], [0], [None], [None], observed=[False], protected=[True])


def test_predictive_plasticity_shadow_preserves_observed_protection_and_no_debit():
    out = allocate_shadow_plasticity([1, -1, 2, 2], [1, 3, None, 99],
                                    energy=.3, forecast=.4, cost=.1, protected=[False, False, False, True])
    # The exact rational reference may leave a sub-ulp residual after the
    # higher-priority requested delta rounds conservatively toward zero.
    assert 0 <= out["proposed_deltas"][0] < 1e-15
    assert -1 <= out["proposed_deltas"][1] < -.999999999999
    exact_spend = Fraction(.1) * sum(Fraction(abs(v)) for v in out["proposed_deltas"])
    assert exact_spend <= Fraction(.3) - Fraction(.5) * Fraction(.4)
    assert out["proposed_deltas"][2:] == [0, 0]
    assert out["unknown_utility_count"] == 1 and out["protected_count"] == 1
    assert out["predicted_charge"] <= .3 - .5 * .4
    assert out["weights_written"] is False and out["energy_debited"] is False
    with pytest.raises(ValueError):
        allocate_shadow_plasticity([math.nan], [None], energy=1, forecast=0, protected=[True])


def test_native_diagnostic_same_attested_pairs_and_state_sha():
    torch = pytest.importorskip("torch")
    from ziwago.config import HippocampusCfg
    from ziwago.cortex.moe_cortex import export_runtime_tree
    from ziwago.memory.hippocampus import Hippocampus
    from ziwago.organism.trainer_handoff import data_sha256
    rows = chain(2) + [record("gapped", 4, 25, 24)]
    hippo = Hippocampus(HippocampusCfg(n_ec=16, n_dg=48, n_ca3=64, n_replay_batch=3), seed=5)
    for idx, row in enumerate(rows):
        rec = vars(row.chronology)
        ca3 = torch.zeros(1, 64)
        ca3[0, idx] = 1
        assert hippo.store_episode(torch.ones(1, 16), torch.zeros(1, 48), ca3, .4 + idx * .1, .1,
                                   chronology=rec, language_payload={"query": torch.ones(64),
                                                                      "target_ids": [17 + idx], "key": str(idx)})
    before = data_sha256(export_runtime_tree(hippo))
    native = native_chronology_audit(hippo, "forward")
    assert data_sha256(export_runtime_tree(hippo)) == before
    assert native["attested_bank_pairs"] == audit_attested_chains(rows)["eligible_transition_count"] == 1
    assert native["candidate"]["expected_blocked"] == 0


def test_control_panel_materializes_shared_rows_and_reports_unmatched_counts():
    from tools.probes.cam_research.cam_replay import compare_replay_strategies
    rows = [record("a",0,10,None,trajectory="a",gain=None),
            record("b",0,10,None,trajectory="b",gain=-5)]
    panel = compare_replay_strategies((r for r in rows), budget=2, now_tick=20,
                                      rare_reserve_fraction=0, exploration_fraction=0)
    assert panel["matched_abstract_budget"]
    assert not panel["matched_selected_event_count"]
    assert panel["plans"]["utility"]["selected_episode_count"] == 0
    assert panel["plans"]["uniform"]["selected_episode_count"] == 2
    assert panel["plans"]["recency"]["selected_episode_count"] == 2
    assert not panel["native_scheduler_activated"]


def test_ei_identity_receipt_exact_and_all_or_none():
    kwargs = dict(excitatory_delta=[1.,2.], inhibitory_delta=[0.,1.],
                  excitatory_activity=[.3,.4], inhibitory_activity=[.2,.1],
                  observed=[True,True], protected=[False,False])
    with pytest.raises(ValueError, match="requires"):
        shadow_ei_credit(**kwargs, contact_ids=["a","b"])
    with pytest.raises(ValueError, match="duplicate"):
        shadow_ei_credit(**kwargs, contact_ids=["a","a"], source_sha256="f"*64, receipt_tick=1)
    out = shadow_ei_credit(**kwargs, contact_ids=["a","b"], source_sha256="f"*64, receipt_tick=1)
    assert out["receipt_scope"] == "caller-attested contact identity"
    assert [r["contact_id"] for r in out["rows"]] == ["a","b"]
    assert out["receipt_tick"] == 1


def test_randomized_plans_obey_budget_and_edges_independent_of_storage_permutation():
    rng = random.Random(2026)
    for seed in range(10):
        rows = []
        for c in range(4):
            for i in range(5):
                if rng.random() < .2:
                    continue
                rows.append(record(f"{c}-{i}",i,100+i,99+i if i else None,
                                   trajectory=f"chain-{c}",cost=rng.choice([.2,.5,1.]),
                                   rare=rng.random() < .25,gain=rng.choice([None,-1.,0.,1.,4.])))
        opts = dict(budget=rng.uniform(0,8),now_tick=200,seed=seed,transition_cost=.15,
                    strategy=rng.choice(["utility","uniform","recency"]),direction=rng.choice(["forward","reverse"]))
        plan = plan_replay(rows, **opts)
        shuffled = rows.copy(); rng.shuffle(shuffled)
        assert plan == plan_replay(shuffled, **opts)
        valid = {tuple(p) for p in plan["eligible_forward_transitions"]}
        if opts["direction"] == "reverse":
            valid = {(b,a) for a,b in valid}
        assert all(tuple(p) in valid for p in plan["selected_transitions"])
        ids = [i for w in plan["windows"] for i in w["episode_ids"]]
        exact = sum((Fraction(next(r.cost for r in rows if r.episode_id == i)) for i in ids),Fraction(0))
        exact += Fraction(opts["transition_cost"])*plan["selected_transition_count"]
        assert len(ids)==len(set(ids)) and exact == Fraction(plan["exact_budget_receipt"]["spent"])
        assert exact <= Fraction(opts["budget"])
