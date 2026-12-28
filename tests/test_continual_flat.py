"""Public CPU contracts for the opt-in A/B experiment. No external assets."""
import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tools.probes.continual.audit import VOCAB_ORDER, classify, summarize
from tools.probes.continual.policy import MarginGuard, TrainingPolicy, margins
from tools.probes.continual.run import make_cases, schedule, training_window
from ziwago.cortex.spiking_language import _PREDICTIONS, _update_projector
from test_wave36_prediction_provenance import fixture


def reference():
    w = torch.tensor([[2., 0., -1.], [0., 0., 1.]])
    x = torch.tensor([1., 0.])
    return w, x, MarginGuard(w, [(x, 0), (x, 2)])


@pytest.mark.parametrize("name", ["adaptive", "compensated"])
def test_accept_largest_safe_grid_fraction_and_preserve_fixed_floor(name):
    w, x, g = reference()
    assert len(g.labels) == 1 and g.floors.tolist() == [1.]
    for expected in (.5, 0.):
        result = g.apply(w, torch.ones(2), torch.tensor([-1., 1., 0.]), 1., name)
        assert result["fraction"] == expected
        assert margins((x @ w)[None], torch.tensor([0])).item() == 1.
        assert w[1, 1] > 0
    assert result["scale"] == (2. if name == "compensated" else 1.)


def test_all_competitors_including_previously_third_column_count():
    w, x, g = reference()
    result = g.apply(w, x, torch.tensor([0., -3., 3.]), 1., "adaptive")
    assert result["fraction"] == .5
    assert (x @ w).argmax().item() == 0


def test_full_feasible_write_matches_stock_and_hard_projection_is_orthogonal():
    for name in ("adaptive", "hard"):
        w, x, g = reference()
        before = w.clone()
        candidate = torch.tensor([.1, 1.])
        error = torch.tensor([1., -1., 0.])
        result = g.apply(w, candidate, error, .2, name)
        if name == "adaptive":
            assert result["fraction"] == 1.
            _update_projector(before, candidate, error, .2)
            assert torch.equal(w, before)
        else:
            assert torch.equal(x @ w, x @ before)
            assert not torch.equal(w, before)


def test_no_correct_old_rows_never_silently_disables_protection():
    w, x, _ = reference()
    g = MarginGuard(w, [(x, 2)])
    before = w.clone()
    with pytest.raises(RuntimeError, match="no correct"):
        g.apply(w, x, torch.ones(3), 1., "adaptive")
    assert torch.equal(w, before)


def test_reject_foreign_mutated_or_nonfinite_before_write():
    w, x, g = reference()
    before = w.clone()
    with pytest.raises(RuntimeError, match="foreign"):
        g.apply(w.clone(), x, torch.ones(3), .2, "adaptive")
    for value in (float("nan"), float("inf"), -1.):
        with pytest.raises(ValueError):
            g.apply(w, x, torch.ones(3), value, "adaptive")
    with pytest.raises(ValueError):
        g.apply(w, x*float("nan"), torch.ones(3), .2, "adaptive")
    assert torch.equal(w, before)
    w.add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        g.apply(w, x, torch.ones(3), .2, "adaptive")


def test_staging_failure_does_not_apply_partial_step():
    w, x, g = reference()
    before = w.clone()

    def fail(staged, *args):
        staged.zero_()
        raise RuntimeError("staged failure")

    with patch("tools.probes.continual.policy._update_projector", fail):
        with pytest.raises(RuntimeError, match="staged failure"):
            g.apply(w, x, torch.ones(3), .2, "adaptive")
    assert torch.equal(w, before)


def test_training_window_restores_instance_on_error():
    _, _, loop = fixture()
    cfg = SimpleNamespace(language_full_window=False)
    core = SimpleNamespace(life=SimpleNamespace(cfg=cfg), spiking_language_loop=loop)
    policy = TrainingPolicy("stock", 102)
    with pytest.raises(RuntimeError):
        with training_window(core, policy, False):
            assert cfg.language_full_window and "learn" in vars(loop)
            raise RuntimeError("stop")
    assert not cfg.language_full_window and "learn" not in vars(loop)
    assert loop.representation_updates_enabled and loop.mesh_synapse_updates_enabled


def test_clocked_stock_preserves_native_update_and_collects_only_scored_train_features():
    _, out, loop = fixture()
    _, ro, ref = fixture()
    policy = TrainingPolicy("stock", 101)
    actual = policy.wrap(loop, False)(out, 102, loop.token_ids, task_modulation=1., modulators={})
    expected = ref.learn(ro, 102, ref.token_ids, task_modulation=1., modulators={})
    assert actual == expected and torch.equal(loop.w_projector, ref.w_projector)
    assert len(policy.examples) == 1 and policy.examples[0][1] == loop.token_to_col[102]
    assert loop not in _PREDICTIONS
    with pytest.raises(RuntimeError, match="unbound"):
        policy.wrap(loop, False)(out, 102, loop.token_ids, task_modulation=1., modulators={})


def test_balanced_orders_have_identical_per_family_schedules_and_exclude_holdout():
    cases = panel()
    for family in "AB":
        for wave in range(1, 4):
            lessons = schedule(cases, family, wave)
            assert len(lessons) == 12
            assert all(c.family == family and c.split == "train" for c in lessons)
            assert {lessons.count(c) for c in lessons} == {3}
            assert all(lessons[i].color != lessons[i+1].color for i in range(0, 12, 2))
    assert schedule(cases, "A", 1)[0].color == "tan"
    assert schedule(cases, "B", 1)[0].color == "pink"


def panel():
    vocab = {}
    return make_cases(lambda s: [vocab.setdefault(s, len(vocab))])


def result(c, ids, clock=0):
    eos = 50256
    event = bool(ids)
    ranks, raw = [], []
    for pos, token in enumerate(ids or [None]):
        target = c.target if not pos else eos if ids[:pos] == [c.target] else None
        start = clock + pos + 1
        ranks.append(dict(eventful=event, target=target, full_vocabulary_count=50257,
                          rank=1 if event else None, winner=token, margin=.1 if event else None,
                          feature_sha256="feature", position=pos, prefix=ids[:pos],
                          tick_before=start, tick_after=start+1, physical_frame_ticks=[start+1]))
        raw.append(dict(position=pos, eventful=event, argmax=token, selected=token,
                        status="selected_by_search" if event else "no_mesh_event",
                        vocabulary=50257, raw_eos=dict(available=event, eos_token_id=eos,
                                                       winner_token_id=token)))
    return dict(case_id=c.key, family=c.family, target=c.target, split=c.split,
                native_surface_verified=True, learned_eos=bool(ids and ids[-1] == eos),
                decision_ids=ids, eventless_decisions=int(not event),
                finish_reason="learned_eos" if ids and ids[-1] == eos else
                              "token_budget" if event else "no_mesh_event",
                observed_output=c.color if ids == [c.target, eos] else "",
                physical_ticks=6, exact_eos=ids == [c.target, eos],
                full_rank=ranks, raw_decisions=raw, observed_vocab_order_sha256=VOCAB_ORDER,
                surface_ids=[t for t in ids if t != eos], decision_count=len(raw),
                observed_distribution_ticks=len(raw))


def test_distinguish_silence_lexical_and_eos_errors():
    c = panel()[0]
    for ids, status in (([], "silent_onset"), ([50256], "immediate_eos"),
                        ([77, 50256], "wrong_word"), ([c.target], "wrong_stop"),
                        ([c.target, 50256], "exact")):
        assert classify(result(c, ids), vars(c), 50256) == status


def records():
    cases = panel()
    start = dict(stage="start", schema=1, order="AB", seed=7, eos=50256,
                 policy="stock", cases=[vars(c) for c in cases], owner={"clock": 0}, source={})
    data = [start]
    for n, label in enumerate(["initial", "A120", "A240", "A360", "B120", "B240", "B360"]):
        if n == 4:
            data.append(dict(stage="protection", policy="stock"))
        if n:
            wave = (n-1) % 3 + 1
            plan = schedule(cases, label[0], wave)
            data.append(dict(stage="train", family=label[0], wave=wave, ticks=120,
                             awake=True, eventless=0, updated=24, schedule=[c.key for c in plan],
                             credits=[dict(target=t, frames=[120*(n-1)+i+1], delta=.5, updated=True)
                                      for i, t in enumerate(t for c in plan for t in (c.target, 50256))]))
        for c in cases:
            ok = n >= 3 and c.family == "A" or n >= 4
            data.append(dict(stage="free", label=label, row=result(c, [c.target, 50256] if ok else [], 120*n)))
        data.append(dict(stage="restore", label=label, count=16,
                         before={"clock": 120*n}, after={"clock": 120*n}))
    data.append(dict(stage="complete", elapsed=1., owner={"clock": 720}))
    return data


def test_audit_rejects_incomplete_rollback_heldout_and_false_scores():
    log = records()
    report = summarize(log)
    assert report["comparisons"]["360"]["joint_screen"] and not report["release_permitted"]
    assert report["train_ticks"] == 720
    for bad in (log[:-1], log + [log[-1]]):
        with pytest.raises(ValueError):
            summarize(bad)
    for stage, field, value in (("restore", "after", {}), ("train", "schedule", ["A-heldout-0-red"]),
                                ("train", "ticks", 119)):
        bad = copy.deepcopy(log)
        next(item for item in bad if item["stage"] == stage)[field] = value
        with pytest.raises(ValueError):
            summarize(bad)
    log[1]["row"]["exact_eos"] = True
    with pytest.raises(ValueError):
        summarize(log)


def clocked_policy():
    # Keep real physical frames, register a fresh two-column native receiver.
    from ziwago.cortex.spiking_language import SpikingLanguageLoop
    moe, out, _ = fixture()
    loop = SpikingLanguageLoop(moe, seed=22)
    loop.ensure_tokens([0, 1])
    scores = loop.predict(out, loop.token_ids)
    winner = int(scores.argmax())
    assert loop.last_spike_nonzero and scores[0] != scores[1]
    loop.mesh_synapse_updates_enabled = loop.representation_updates_enabled = False
    policy = TrainingPolicy("adaptive", winner)
    policy.examples.append((loop.last_features.clone(), winner))
    policy.start_second(loop.w_projector)
    return loop, out, policy, winner


def test_gated_eos_consumes_real_credit_without_projector_write():
    loop, out, policy, eos = clocked_policy()
    before = loop.w_projector.clone()
    result = policy.wrap(loop, True)(out, eos, loop.token_ids, task_modulation=1., modulators={})
    assert result["updated"] and result["readout_applied_delta_norm"] == 0.
    assert policy.receipts[0]["skip"] == "already_correct_eos"
    assert out._credit_used and loop not in _PREDICTIONS
    assert torch.equal(loop.w_projector, before) and loop.projector_updates_enabled


def test_live_adaptive_writer_preserves_native_scalar_preflight_and_retry():
    loop, out, policy, eos = clocked_policy()
    fn = policy.wrap(loop, True)
    old = loop.learning_rate
    loop.learning_rate = float("nan")
    with pytest.raises(ValueError):
        fn(out, 1-eos, loop.token_ids, task_modulation=1., modulators={})
    assert loop in _PREDICTIONS and not policy.receipts and loop.projector_updates_enabled
    loop.learning_rate = old
    result = fn(out, 1-eos, loop.token_ids, task_modulation=1., modulators={})
    assert result["updated"] and loop not in _PREDICTIONS and loop.projector_updates_enabled
    assert policy.receipts[0]["min_slack"] >= 0


def test_abstain_before_projector_write_on_wrong_optimizer():
    loop, out, policy, _ = clocked_policy()
    loop.projector_optimizer = "rmsprop"
    with pytest.raises(ValueError, match="SGD"):
        policy.wrap(loop, True)
    assert loop in _PREDICTIONS and not getattr(out, "_credit_used", False)


def test_paired_comparison_requires_same_initial_and_first_stage_trajectory():
    from tools.probes.continual.audit import paired
    log = records()
    log[0]["source"] = {"runtime_source_sha256": "runtime", "diagnostic_source_sha256": "free"}
    baseline = summarize(log)
    alternative = copy.deepcopy(baseline)
    alternative["policy"] = "adaptive"
    assert paired(baseline, alternative)["changes"]["120"]["old_retained"]["lost"] == []
    log[1]["row"]["observed_output"] = "changed"
    with pytest.raises(ValueError, match="first_stage_sha256"):
        paired(summarize(log), alternative)
    alternative["seed"] += 1
    with pytest.raises(ValueError, match="seed"):
        paired(baseline, alternative)


def test_transfer_changes_wording_without_changing_label_or_training():
    from tools.probes.continual.run import transfer_panel
    primary = panel()
    extra = transfer_panel(primary)
    assert len({c.prompt for c in primary + extra}) == 32
    assert {c.split for c in extra} == {"heldout"}
    assert all(c.color in c.prompt for c in extra)
    assert all(schedule(primary + extra, f, 1) == schedule(primary, f, 1) for f in "AB")
    log = records()
    log[0]["transfer"] = True
    terminal = log.pop()
    log.append(dict(stage="transfer", cases=[vars(c) for c in extra]))
    for c in extra:
        log.append(dict(stage="free", label="transfer", row=result(c, [c.target, 50256], 720)))
    log.append(dict(stage="restore", label="transfer", count=16, before={"clock": 720}, after={"clock": 720}))
    log.append(terminal)
    report = summarize(log)
    assert len(report["transfer"]) == 16 and report["eval_ticks"] == 6*128
    for variant in ("swapped", "novel"):
        assert len(report["transfer_contrasts"][variant]["both_correct"]) == 4
    log[-2]["after"]["clock"] += 1
    with pytest.raises(ValueError, match="transfer panel changed owner"):
        summarize(log)


def test_paired_entry_is_full_runtime_and_logged_once_per_output():
    from tools.probes.continual.run import shared_prefix
    protected, stock = [], []
    emit = shared_prefix(lambda s, **row: protected.append((s, row)),
                         lambda s, **row: stock.append((s, row)))
    emit("start", policy="adaptive", seed=5)
    emit("restore", after={"state": "same"})
    assert protected[0][1]["policy"] == "adaptive" and stock[0][1]["policy"] == "stock"
    assert protected[1] == stock[1]
    log = records()
    log[0]["shared_first_stage"] = True
    receipt = next(r for r in log if r["stage"] == "protection")
    receipt["entry"] = {"clock": 360}
    assert summarize(log)["shared_first_stage"]
    receipt["entry"]["state"] = "alien"
    with pytest.raises(ValueError, match="branch entry"):
        summarize(log)


def test_native_restore_fails_closed_even_when_clock_matches():
    from tools.probes.continual.run import restore_branch
    captured = []
    core = SimpleNamespace(load_runtime_state=lambda snap, **kw: captured.append((snap, kw)))
    with patch("tools.probes.continual.run.owner", return_value={"clock": 360, "state": "changed"}):
        with pytest.raises(RuntimeError, match="not restored"):
            restore_branch(core, "snapshot", {"clock": 360, "state": "old"})
    assert captured == [("snapshot", {"remove_missing_attributes": True})]


def test_audit_checks_stop_against_raw_native_winner_and_physical_frames():
    log = records()
    row = log[-3]["row"]
    stop = row["full_rank"][-1]
    stop["winner"] = 0
    with pytest.raises(ValueError, match="argmax"):
        summarize(log)
    stop["winner"] = 50256
    stop["physical_frame_ticks"] = []
    with pytest.raises(ValueError, match="window"):
        summarize(log)
    log = records()
    log[1]["row"]["observed_vocab_order_sha256"] = "reordered"
    with pytest.raises(ValueError, match="vocabulary order"):
        summarize(log)


def test_drift_counts_changed_old_first_reads_even_when_the_answer_is_correct():
    log = records()
    item = next(x for x in log if x["stage"] == "free" and x["label"] == "B360")
    item["row"]["full_rank"][0]["feature_sha256"] = "changed"
    final = summarize(log)["comparisons"]["360"]
    assert final["old_changed_first_reads"] == [item["row"]["case_id"]]
    assert len(final["old_retained"]) == 8


def test_table_displays_all_doses_and_silences():
    from tools.probes.continual.audit import table
    text = table([summarize(records())])
    assert "| AB | stock | initial | 0 | 0 | 0 | 0 | 0 | 16 |" in text
    assert "| AB | stock | A360 | 8 | 4 | 0 | 0 | 0 | 8 |" in text
    assert "| AB | stock | B360 | 8 | 4 | 8 | 4 | 0 | 0 |" in text


def test_age_control_uses_real_ticks_and_restores_learning_flags():
    from test_scco_integration import reduced
    from tools.probes.continual.run import idle_control
    core = reduced()
    loop = core.spiking_language_loop
    loop.ensure_tokens([0, 1, 2])
    trace = idle_control(core, 4)
    assert trace["clocks"] == [1, 2, 3, 4] and core.chemistry.tick == 4
    assert trace["before"] == trace["after"]
    assert core.learning_enabled and core.life.learning_enabled and loop.learning_enabled
    with patch.object(core.life, "tick", return_value=None):
        with pytest.raises(RuntimeError, match="idle control diverged"):
            idle_control(core, 1)
    assert core.learning_enabled and core.life.learning_enabled and loop.learning_enabled


def test_audit_separates_idle_time_from_training_dose():
    source = records()
    log = source[:18]  # start, 16 free decisions, initial restore
    log[0].update(idle_first=True, order="B")
    log[0]["owner"]["projector"] = "W"
    log[-1]["before"]["projector"] = log[-1]["after"]["projector"] = "W"
    log.append(dict(stage="idle", before=["frozen", "W"], after=["frozen", "W"],
                    phase="awake", clocks=list(range(1, 361))))
    for item in source[18:]:
        if item.get("label") == "A360":
            item["label"] = "idle360"
            if item["stage"] == "restore":
                item["before"]["projector"] = item["after"]["projector"] = "W"
        elif item.get("family") == "B":
            item["wave_idx"] = item["wave"] + 3
        elif not (item.get("label", "").startswith("B") or item["stage"] == "complete"):
            continue
        log.append(item)
    report = summarize(log)
    assert report["idle_ticks"] == report["train_ticks"] == 360
    assert "idle360" in report["panels"] and not report["comparisons"]
    log[18]["clocks"].pop()
    with pytest.raises(ValueError, match="idle control"):
        summarize(log)


def test_one_color_for_every_object_fails_contrast_despite_four_exact_answers():
    from tools.probes.continual.audit import color_contrasts
    cases = [vars(c) for c in panel()]
    rows = {c["key"]: {"answer": "pink", "status": "exact" if c["color"] == "pink" else "wrong_word"}
            for c in cases}
    assert sum(r["status"] == "exact" for r in rows.values()) == 4
    result = color_contrasts(cases, rows)
    assert result == {"both_correct": [], "pairs": 8, "answers": {"pink": 16}}
    for c in cases:
        rows[c["key"]].update(answer=c["color"], status="exact")
    assert len(color_contrasts(cases, rows)["both_correct"]) == 8
