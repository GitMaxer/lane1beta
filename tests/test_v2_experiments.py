"""Cheap experiment contracts: no corpus, no downloads, no trained full-model run."""
from dataclasses import replace
import json
from pathlib import PureWindowsPath
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_v2_spec as cli
from ziwago.v2_spec.config import Config, HARD, NONE
from ziwago.v2_spec.experiments import (
    CONDITIONS, FRONTIER_CONDITIONS, NOISES, SEEDS, PointerModel, SurfaceMarkov, SurfaceVocabulary,
    UnsupportedCondition, V1Baseline, acceptance_report, aggregate_seeds,
    common_gold, compact_evaluation, condition_config, construction_fixtures,
    evaluation_summary, fingerprint, implicit_closure_probe, make_model, manual_fixture_traces,
    paired_comparison, position_key, random_key, summarize,
)
from ziwago.v2_spec.state import Token


def tiny_documents():
    return [[Token("She", "she", "PRON", "nsubj", 2, "SUBJ"),
             Token("sings", "sing", "VERB", "root", 0, "PRED"),
             Token(".", ".", "PUNCT", "punct", 2, "BOUNDARY")],
            [Token("He", "he", "PRON", "nsubj", 2, "SUBJ"),
             Token("leaves", "leave", "VERB", "root", 0, "PRED"),
             Token(".", ".", "PUNCT", "punct", 2, "BOUNDARY")]]


def test_seed_statistics_are_v2_and_reproducible():
    records = {1: {"joint": .1}, 2: {"joint": .2}, 3: {"joint": .3}}
    first = aggregate_seeds(records)
    assert first == aggregate_seeds(records)
    assert first["seeds"] == [1, 2, 3]
    assert first["bootstrap_seed"] == 2025
    assert first["bootstrap_n"] == 10000
    stats = first["metrics"]["joint"]
    assert stats["mean"] == pytest.approx(.2)
    assert stats["std"] == pytest.approx(.1)
    assert set(stats["by_seed"]) == {"1", "2", "3"}
    with pytest.raises(ValueError):
        aggregate_seeds({42: {"joint": 0}, 43: {"joint": 0}, 44: {"joint": 0}})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "0.5"])
def test_statistics_reject_invalid_measurements(bad):
    with pytest.raises(ValueError):
        aggregate_seeds({1: {"x": bad}, 2: {"x": 0.0}, 3: {"x": 0.0}})


def test_missing_seed_and_metric_are_not_zero_filled():
    with pytest.raises(ValueError):
        aggregate_seeds({1: {"x": 1.0}, 2: {"x": 2.0}})
    with pytest.raises(ValueError):
        aggregate_seeds({1: {"x": 1.0}, 2: {"y": 2.0}, 3: {"x": 3.0}})
    single = aggregate_seeds({7: {"x": 1.0}}, seeds=(7,))
    assert single["inferential"] is False
    assert single["metrics"]["x"]["std"] is None


def test_bootstrap_preserves_seed_pairing():
    right = {s: {"joint": v} for s, v in zip(SEEDS, (.1, .5, .9))}
    left = {s: {"joint": row["joint"] + .02} for s, row in right.items()}
    paired = paired_comparison(left, right)
    assert paired["metrics"]["joint"]["ci95"] == pytest.approx([.02, .02])
    with pytest.raises(ValueError):
        paired_comparison(left, {1: right[1], 2: right[2], 4: right[3]})


def test_random_key_uses_only_past_and_is_order_independent():
    first = SimpleNamespace(surface_words=["She", "sings"], absolute_pos=2, future="secret", role="SUBJ")
    second = SimpleNamespace(surface_words=["She", "sings"], absolute_pos=2, future="changed", role="IOBJ")
    key = random_key(first, seed=1)
    random_key(SimpleNamespace(surface_words=["elsewhere"], absolute_pos=99), seed=3)
    assert np.array_equal(key, random_key(second, seed=1))
    assert np.linalg.norm(key) == pytest.approx(1)
    assert key.shape == (128,)
    assert not np.array_equal(key, random_key(second, seed=2))
    second.surface_words = ["He", "sings"]
    assert not np.array_equal(key, random_key(second, seed=1))


def test_position_key_cannot_read_surface_or_oracle_state():
    class PositionOnly:
        absolute_pos = 7

        @property
        def surface_words(self):
            raise AssertionError("position-only key read surfaces")

    key = position_key(PositionOnly())
    assert np.array_equal(key, position_key(SimpleNamespace(absolute_pos=7, role="anything")))
    assert not np.array_equal(key, position_key(SimpleNamespace(absolute_pos=8)))
    assert np.linalg.norm(key) == pytest.approx(1)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_all_conditions_have_callable_factory(condition):
    class Factory:
        def __init__(self, config, retrieval_only=False):
            self.config, self.retrieval_only = config, retrieval_only
            self.key_function = lambda state: state.key()

    result = make_model(condition, Config(index_backend="exact"), frontier_factory=Factory)
    if condition == "B3":
        assert result.retrieval_only is True
        assert result.config.lambda_m == 0
        assert result.config.depletion == result.config.eos == "none"
        assert not result.config.semantic_enabled
    if condition in {"B0", "B1"}:
        assert result.key_function(SimpleNamespace(surface_words=[], absolute_pos=0)).shape == (128,)
    if condition in {"B4", "B6"}:
        assert isinstance(result, V1Baseline)
    if condition == "B5":
        assert isinstance(result, PointerModel)


def test_ablation_is_one_explicit_change_not_global_config_mutation():
    config = Config()
    expected = {"A1": ("stack_enabled", False), "A2": ("semantic_enabled", False),
                "A3": ("depletion", "hard"), "A4": ("eos", "hard"),
                "A5": ("rho_rec", 0), "A6": ("learning", "eprop"),
                "A7": ("learning", "ff"), "A8": ("index_backend", "exact")}
    for condition, (name, value) in expected.items():
        assert getattr(condition_config(condition, config), name) == value
    assert config == Config()
    with pytest.raises(ValueError):
        condition_config("unknown", config)


def test_markov_predicts_before_teacher_token_and_never_uses_gold_roles():
    docs = tiny_documents()
    model = SurfaceMarkov(Config(index_backend="exact", max_steps=8))
    report = model.fit(docs)
    assert isinstance(report, dict) and report is not model
    first = [*docs[0]]
    changed_future = [first[0], Token("dances", "dance", "VERB", role="IOBJ"), first[2]]
    left = model.evaluate([first])
    right = model.evaluate([changed_future])
    # First two predictions see the same prefixes; only then may the teacher change history.
    assert left["predictions"][0][:2] == right["predictions"][0][:2]
    relabelled = [replace(token, role="NEG", deprel="iobj", head=0) for token in first]
    assert model.evaluate([relabelled])["predictions"] == left["predictions"]
    assert len(left["gold"][0]) == len(first) + 1
    assert left["gold"][0][-1] == ("EOS", "EOS", NONE, "EOS")
    assert model.validate([first])["recall_at_32"] is None
    assert "dances" not in model.vocabulary.tokens


def test_markov_backoff_and_autonomous_have_no_test_leakage():
    model = SurfaceMarkov(Config(max_steps=7))
    docs = tiny_documents()
    model.fit(docs)
    snapshot = model.fingerprint()
    a = model.evaluate([docs[0]], mode="autonomous", p_noise=0.0)
    b = model.evaluate([docs[1]], mode="autonomous", oracle_concept=True, p_noise=1.0)
    assert a["predictions"] == b["predictions"]
    assert model.fingerprint() == snapshot
    row, detail, _ = model._predict(["unseen", "prefix", "token"], None)
    assert detail["order"] == 0
    assert row[0] in {".", "EOS", "He", "She", "leaves", "sings"}
    assert model.generate("She", max_steps=1)["max_steps"] == 1


@pytest.mark.parametrize("model_class", [SurfaceMarkov, PointerModel])
@pytest.mark.parametrize("mode,eos_positions,early,unfinished,exhausted", [
    ("teacher_forcing", (0, 1), 2, 1, 0),
    ("teacher_forcing", (), 0, 1, 0),
    ("teacher_forcing", (3,), 0, 0, 0),
    ("autonomous", (0,), 1, 0, 0),
    ("autonomous", (), 0, 1, 1),
    ("autonomous", (3,), 0, 0, 0),
])
def test_surface_eos_counters_are_positional_and_terminal(
        monkeypatch, model_class, mode, eos_positions, early, unfinished, exhausted):
    docs = tiny_documents()
    model = model_class(Config(max_steps=4))
    model.fit(docs)

    def predict(history, _cursor):
        row = ("EOS", "EOS", NONE, "EOS") if len(history) in eos_positions else ("She", "SUBJ", 0, "NONE")
        return row, {"route": "surface"}, []

    monkeypatch.setattr(model, "_predict", predict)
    raw = model.evaluate(docs, mode=mode)
    assert raw["counters"] == {"early_eos": early * 2, "documents_without_eos": unfinished * 2,
                               "budget_exhausted": exhausted * 2}
    assert {"premature_eos", "missing_eos"} <= set(raw["not_applicable_counters"])
    assert raw["documents_without_eos_rate"] == unfinished
    compact = compact_evaluation(raw)
    assert compact["counters"] == raw["counters"]
    assert compact["counter_semantics"] == raw["counter_semantics"]
    for name, rate in (("early_eos", early), ("documents_without_eos", unfinished), ("budget_exhausted", exhausted)):
        assert compact["rates"][name + "_rate"] == rate
        assert compact["rate_denominators"][name] == len(docs)
    assert "missing_eos_rate" not in compact["rates"]
    assert "premature_eos_rate" not in compact["rates"]


@pytest.mark.parametrize("model_class", [SurfaceMarkov, PointerModel])
@pytest.mark.parametrize("ended", [False, True])
def test_surface_generation_reports_real_budget_termination(monkeypatch, model_class, ended):
    model = model_class(Config(max_steps=1))
    model.fit(tiny_documents())
    row = ("EOS", "EOS", NONE, "EOS") if ended else ("She", "SUBJ", 0, "NONE")
    monkeypatch.setattr(model, "_predict", lambda *_: (row, {"route": "surface"}, []))
    result = model.generate()
    assert result["counters"] == {"documents_without_eos": int(not ended), "budget_exhausted": int(not ended)}
    assert result["termination"] == ("EOS" if ended else "max_steps")
    assert {"early_eos", "premature_eos", "missing_eos"} <= set(result["not_applicable_counters"])


def test_pointer_control_has_real_local_successors_and_global_fallback():
    doc = tiny_documents()[0]
    model = PointerModel(Config(k_mem=1, max_steps=8))
    model.fit([doc])
    row, detail, selection = model._predict([], None)
    assert detail["route"] == "global"
    cursor = model._consume(selection, row[0])
    next_row, detail, _ = model._predict([row[0]], cursor)
    assert next_row[0] == "sings"
    assert detail["route"] == "pointer"
    assert model.successors[-1] == -1  # never cross an EOS/document edge
    _, detail, _ = model._predict(["mismatched"], [])
    assert detail["route"] == "global"
    assert "replica" in model.training_report["label"]
    before = model.fingerprint()
    model.evaluate([doc])
    assert model.fingerprint() == before


@pytest.mark.parametrize("condition", ["B4", "B6"])
def test_v1_tiny_fixture_is_explicitly_unsupported(condition):
    model = V1Baseline(condition)
    report = model.fit(tiny_documents())
    assert report["status"] == "unsupported"
    assert ">=255" in report["reason"]
    with pytest.raises(UnsupportedCondition):
        model.evaluate(tiny_documents())
    assert "Acc_joint" not in report


@pytest.mark.parametrize("condition", ["B4", "B6"])
def test_v1_native_eos_counters_are_not_relabelled_as_v2_clause_events(condition):
    from ziwago.v1_spec.state import NONE as V1_NONE

    docs = tiny_documents()[:1]
    model = V1Baseline(condition)
    model.training_report = {"status": "complete"}
    model.common_vocabulary = SurfaceVocabulary(docs)
    model.vocabulary = SimpleNamespace(concept=lambda _token: V1_NONE)
    rows = [("EOS", "EOS", V1_NONE, "EOS"), *[("She", "SUBJ", 0, "NONE")] * 3]
    native_counters = {"premature_eos": 1, "missing_eos": 1, "a_empty_fallback": 2, "invalid_eos_attempt": 3}
    model.decoder = SimpleNamespace(run=lambda *_a, **_kw: {
        "predictions": rows, "counters": native_counters, "diagnostics": {}, "trace": []})
    result = compact_evaluation(model.evaluate(docs))
    assert result["native_v1_counters"] == native_counters
    assert "not v2 clause-limit" in result["native_v1_counter_semantics"]["missing_eos"]
    assert {"premature_eos", "missing_eos"}.isdisjoint(result["counters"])
    assert {"premature_eos", "missing_eos"} <= set(result["not_applicable_counters"])
    assert result["counters"]["early_eos"] == 1
    assert result["counters"]["documents_without_eos"] == 1
    assert result["counters"]["budget_exhausted"] == 0
    assert result["rates"]["documents_without_eos_rate"] == 1
    assert result["rates"]["a_empty_fallback_rate"] == .5
    assert "missing_eos_rate" not in result["rates"]
    assert "premature_eos_rate" not in result["rates"]


def test_missing_extra_rows_and_eos_share_one_metric_contract():
    gold = [[("She", "SUBJ", 0, "NONE"), ("EOS", "EOS", NONE, "EOS")]]
    missing = evaluation_summary(gold, [[gold[0][0]]])
    assert missing["Acc_joint"] == .5
    assert missing["EOS_recall"] == missing["EOS_F1"] == 0
    extra = evaluation_summary(gold, [[*gold[0], ("noise", "MOD", 2, "NONE")]])
    assert extra["Acc_joint"] == pytest.approx(2 / 3)
    assert extra["micro_denominator"] == 3


def test_compact_report_keeps_diagnostics_but_not_giant_predictions():
    model = SurfaceMarkov()
    model.fit(tiny_documents())
    raw = model.evaluate(tiny_documents(), trace_limit=2)
    result = compact_evaluation(raw, trace_limit=1)
    assert "predictions" not in result and "gold" not in result
    assert result["predictions_sha256"] == fingerprint(raw["predictions"])
    assert len(result["traces"]) == 1
    assert result["diagnostics"] == raw["diagnostics"]
    nested = {k: v for k, v in raw.items() if not k.startswith(("Acc_", "Macro_"))}
    nested["metrics"] = {k: v for k, v in raw.items() if k.startswith(("Acc_", "Macro_"))}
    assert compact_evaluation(nested)["Acc_joint"] == result["Acc_joint"]
    with pytest.raises(ValueError):
        compact_evaluation({**raw, "Acc_joint": -1})


def test_compact_report_separates_clause_events_from_unfinished_documents():
    docs = tiny_documents()
    vocabulary = SurfaceVocabulary(docs)
    gold = [common_gold(doc, vocabulary) for doc in docs]
    predicted = [gold[0], gold[1][:-1]]
    counters = {"missing_eos": 5, "premature_eos": 2, "early_eos": 3,
                "documents_without_eos": 1, "budget_exhausted": 1}
    raw = {"metrics": {**evaluation_summary(gold, predicted), "missing_eos_rate": 1.0,
                       "documents_without_eos_rate": .5, "clause_limit_events_per_document": 2.5},
           "gold": gold, "predictions": predicted, "counters": counters, "diagnostics": {}}
    compact = compact_evaluation(raw)
    assert compact["counters"] == counters
    assert compact["rates"]["clause_limit_events_per_document"] == 2.5
    assert compact["rates"]["missing_eos_rate"] == compact["missing_eos_rate"] == .5
    assert compact["rates"]["documents_without_eos_rate"] == compact["documents_without_eos_rate"] == .5
    assert "Compatibility alias" in compact["rate_definitions"]["missing_eos_rate"]
    assert compact["rate_denominators"]["missing_eos"] == len(docs)
    assert raw["metrics"]["missing_eos_rate"] == 1.0  # do not mutate the model's report


def test_compact_report_derives_completion_without_fabricating_sparse_counters():
    gold = [[("EOS", "EOS", NONE, "EOS")]]
    predicted = [[]]
    result = compact_evaluation({**evaluation_summary(gold, predicted), "gold": gold,
        "predictions": predicted, "counters": {}, "diagnostics": {}, "stack_overflow_rate": 0.0})
    assert result["counters"] == {}
    assert result["rates"]["documents_without_eos_rate"] == 1
    assert result["rates"]["stack_overflow_rate"] == 0
    assert "missing_eos_rate" not in result["rates"]


def test_counterfactual_annotations_cover_iobj_closures_and_boundaries():
    fixtures = construction_fixtures()
    assert list(fixtures) == [f"C{i}" for i in range(1, 11)]
    assert fixtures["C3"].documents[0][2].role == "IOBJ"
    assert fixtures["C3"].documents[0][2].deprel == "iobj"
    assert fixtures["C4"].target_closures == ((4, 1),)
    assert fixtures["C5"].target_closures == ((11, 2),)
    assert "no COMP" in fixtures["C6"].limitation
    assert all(t.lemma not in {"that", "which", "who"} for t in fixtures["C6"].documents[0])
    doc = fixtures["C9"].documents[0]
    gold = common_gold(doc, SurfaceVocabulary([doc]))
    assert all(row[3] == "NONE" for t, row in zip(doc, gold) if t.text == ",")
    assert sum(t.text in HARD for t in fixtures["C10"].documents[0]) == 2
    for fixture in fixtures.values():
        assert len(fixture.documents) == 3
        assert len({tuple(t.text for t in doc) for doc in fixture.documents}) == 3
        assert fixture.report()["acceptance_eligible"] is False


def test_separate_implicit_closure_probe_targets_pop_without_comma():
    probe = implicit_closure_probe()
    position = probe["target_closures"][0][0]
    assert probe["name"] == "I1_no_comma_relative_closure"
    assert probe["commas_before_closure"] == ()
    assert probe["gold_actions"][position] == "POP"
    assert probe["document"][position].text == "slept"
    assert probe["action_report"]["counts"]["implicit_closure"] == 1
    assert probe["acceptance_eligible"] is False


def test_manual_traces_use_live_controller_and_do_not_certify_acceptance():
    report = manual_fixture_traces(seed=1)
    assert report["basic_transitions_pass"]
    assert len(report["traces"]) == 30
    assert report["acceptance_eligible"] is False
    c6 = next(r for r in report["traces"] if r["construction"] == "C6" and r["variant"] == "base")
    assert all(r["after"]["depth"] == 0 for r in c6["trace"])
    c9 = next(r for r in report["traces"] if r["construction"] == "C9" and r["variant"] == "base")
    assert all(r["after"]["state"] != "BOUNDARY" for r in c9["trace"] if r["word"] == ",")


def _record(condition, seed, dataset="manual_fixtures", joint=.5):
    return {"condition": condition, "seed": seed, "dataset": dataset, "construction": "C1",
            "automaton": "manual", "mode": "teacher_forcing", "oracle_concept": False,
            "oracle_boundary": True, "p_noise": 0.0, "comparison_id": "same-corpus",
            "status": "complete", "evaluation": {"Acc_joint": joint, "diagnostics": {"events": seed}}}


def test_summaries_only_compare_same_corpus_regime_and_seed():
    records = [_record(c, s, joint=.6 if c == "full" else .4) for c in ("full", "B2") for s in SEEDS]
    summaries, comparisons = summarize(records)
    assert all(r["status"] == "complete" for r in summaries)
    paired = next(r for r in comparisons if r["right"] == "B2")
    assert paired["statistics"]["metrics"]["Acc_joint"]["ci95"] == pytest.approx([.2, .2])
    records[-1]["comparison_id"] = "another-corpus"
    _, comparisons = summarize(records)
    assert next(r for r in comparisons if r["right"] == "B2")["status"] == "not_evaluated"
    with pytest.raises(ValueError):
        summarize([_record("full", 1), _record("full", 1)])


def test_perfect_smoke_or_missing_experiments_cannot_pass_acceptance():
    smoke = [_record("full", s, joint=1.0) for s in SEEDS]
    report = acceptance_report(smoke, {"basic_transitions_pass": True})
    assert report["status"] == "not_evaluated"
    assert report["fixture_results_are_acceptance"] is False
    assert any("acceptance corpus" in reason for reason in report["missing_evidence"])
    assert acceptance_report([])["status"] == "not_evaluated"


def args(*options):
    return cli.parse_args(["--output", "D:/results/v2.json", *options], check_paths=False)


def test_cli_defaults_are_small_explicit_and_v2_seeded():
    parsed = args()
    assert parsed.conditions == ["full"]
    assert parsed.seeds == [1, 2, 3]
    assert parsed.modes == ["teacher_forcing"]
    assert parsed.noise_levels == [0.0]
    assert len(cli.planned_cells(parsed)) == 3
    assert parsed.train_count is None


def test_cli_matrix_crosses_every_requested_regime():
    parsed = args("--matrix")
    cells = cli.planned_cells(parsed)
    assert set(parsed.conditions) == set(CONDITIONS)
    assert parsed.noise_levels == list(NOISES)
    assert len(cells) == len(CONDITIONS) * 3 * 2 * 2 * 5 * 2 * 2
    assert {c["oracle_boundary"] for c in cells} == {False, True}
    assert {c["oracle_concept"] for c in cells} == {False, True}
    assert len({tuple(sorted(c.items())) for c in cells}) == len(cells)


@pytest.mark.parametrize("options", [
    ["--conditions", "B7"], ["--train-count", "0"], ["--max-steps", "0"],
    ["--dev-count", "-1"], ["--trace-limit", "-1"], ["--noise-levels", "nan"],
    ["--noise-levels", "1.2"], ["--seeds", "1", "1"], ["--seeds", "-1"],
    ["--k-mem", "65", "--shortlist", "64"], ["--ram-pct", "90"], ["--cpu-pct", "80"],
    ["--save-model", "D:/results/checkpoint.npz"], ["--prompt", "She sings"],
    ["--checkpoint", "D:/results/checkpoint.npz", "--matrix"],
])
def test_cli_rejects_bad_conditions_and_budgets_without_writes(options, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("validation wrote an artifact")
    monkeypatch.setattr(cli, "atomic_json", forbidden)
    with pytest.raises(SystemExit):
        args(*options)


def test_generation_only_checkpoint_has_no_experiment_plan():
    parsed = args("--checkpoint", "D:/results/checkpoint.npz")
    assert cli.planned_cells(parsed) == []
    assert parsed.prompt == ""
    parsed = args("--seeds", "1", "--save-model", "D:/results/checkpoint.npz", "--prompt", "She")
    assert parsed.save_model.name == "checkpoint.npz"


def test_stack_label_plan_is_per_frontier_group_not_evaluation_cell():
    parsed = args("--matrix")
    paths = cli.planned_stack_label_paths(parsed)
    expected_conditions = {"full", "B0", "B1", "B3", *(f"A{i}" for i in range(1, 9))}
    assert set(FRONTIER_CONDITIONS) == expected_conditions
    assert len(paths) == len(expected_conditions) * len(SEEDS) * 2
    assert len(set(paths.values())) == len(paths)
    for (condition, seed, automaton), path in paths.items():
        assert condition in expected_conditions
        assert path.parent == parsed.output.parent
        assert path.name == f"v2.{condition}.seed{seed}.{automaton}.stack_labels.csv"
    assert cli.planned_stack_label_paths(args("--conditions", "B2", "B4", "B5", "B6")) == {}
    assert cli.planned_stack_label_paths(args("--checkpoint", "D:/results/model.npz")) == {}


@pytest.fixture
def artifact_paths(monkeypatch):
    """Exercise Windows path policy without touching any drive or creating artifacts."""
    fs = SimpleNamespace(existing=set(), missing_parents=set(), aliases={}, checked=[])

    class ArtifactPath(PureWindowsPath):
        def is_dir(self):
            return self not in fs.missing_parents

        def is_file(self):
            return self == ArtifactPath("D:/inputs/cache.json")

        def exists(self):
            fs.checked.append(self)
            return self in fs.existing

        def resolve(self):
            return fs.aliases.get(self, self)

    fs.path = ArtifactPath
    monkeypatch.setattr(cli, "Path", ArtifactPath)
    return fs


@pytest.mark.parametrize("limited_child", [False, True])
def test_all_csv_paths_are_checked_before_runner_or_limiter_writes(
        artifact_paths, monkeypatch, capsys, limited_child):
    options = ["--output", "D:/results/v2.json", "--cache", "D:/inputs/cache.json", "--matrix"]
    if limited_child:
        options.append("--limited-child")
        artifact_paths.existing.add(artifact_paths.path("D:/results/v2.run.log"))
    parsed = cli.parse_args(options, check_paths=False)
    planned = list(cli.planned_stack_label_paths(parsed).values())
    artifact_paths.existing.add(planned[-1])
    monkeypatch.setattr(cli, "in_capped_job", lambda: limited_child)

    def forbidden(*_a, **_kw):
        raise AssertionError("CSV preflight must precede every write/model allocation")

    monkeypatch.setattr(cli, "execute", forbidden)
    monkeypatch.setattr(cli, "atomic_json", forbidden)
    monkeypatch.setattr(cli.subprocess, "run", forbidden)
    with pytest.raises(SystemExit):
        cli.main(options)
    assert "Refusing to overwrite an existing artifact" in capsys.readouterr().err
    assert set(planned) <= set(artifact_paths.checked)


@pytest.mark.parametrize("target", ["cache", "output", "save_model", "log", "csv"])
def test_csv_paths_share_the_input_output_no_alias_policy(artifact_paths, target, capsys):
    options = ["--cache", "D:/inputs/cache.json", "--seeds", "1"]
    options += ["--automata", "manual", "trained"] if target == "csv" else ["--save-model", "D:/results/model.npz"]
    parsed = args(*options)
    csvs = list(cli.planned_stack_label_paths(parsed).values())
    alias = (csvs[-1] if target == "csv" else parsed.output.with_suffix(".run.log") if target == "log"
             else getattr(parsed, target))
    artifact_paths.aliases[csvs[0]] = alias
    with pytest.raises(SystemExit):
        cli.validate_arguments(parsed, cli.build_parser())
    assert "must be distinct" in capsys.readouterr().err


@pytest.mark.parametrize("bad_path,message", [
    ("C:/results/labels.csv", "absolute D: path"),
    ("D:/missing/labels.csv", "parent must already exist"),
])
def test_csv_paths_share_drive_and_parent_policy(artifact_paths, monkeypatch, capsys, bad_path, message):
    parsed = args("--cache", "D:/inputs/cache.json", "--seeds", "1")
    path = artifact_paths.path(bad_path)
    artifact_paths.missing_parents.add(artifact_paths.path("D:/missing"))
    monkeypatch.setattr(cli, "planned_stack_label_paths", lambda _args: {("full", 1, "trained"): path})
    with pytest.raises(SystemExit):
        cli.validate_arguments(parsed, cli.build_parser())
    assert message in capsys.readouterr().err


def test_atomic_json_nonfinite_error_cannot_corrupt_previous_status(tmp_path):
    path = tmp_path / "result.json"
    cli.atomic_json(path, {"status": "running"})
    with pytest.raises(ValueError):
        cli.atomic_json(path, {"status": "complete", "metric": float("nan")})
    assert json.loads(path.read_text())["status"] == "running"
    cli.atomic_json(path, {"status": "error", "error": "explicit failure"})
    assert json.loads(path.read_text())["status"] == "error"
    assert not list(tmp_path.glob("*.tmp"))


def test_execute_cannot_bypass_limiter(monkeypatch):
    monkeypatch.setattr(cli, "in_capped_job", lambda: False)
    with pytest.raises(RuntimeError, match="Job Object"):
        cli.execute(args())


def test_path_validator_protects_c_drive_before_any_file_write():
    with pytest.raises(SystemExit):
        cli.parse_args(["--output", "C:/Users/yarma/Desktop/Ziwago18/data/overwrite.json"])


def test_absent_frontier_hooks_are_reported_not_silently_ignored():
    with pytest.raises(UnsupportedCondition, match="surface_words"):
        random_key(SimpleNamespace(absolute_pos=0))

    class OldFactory:
        def __init__(self, config):
            self.config = config

    with pytest.raises(UnsupportedCondition, match="retrieval_only"):
        make_model("B3", Config(), frontier_factory=OldFactory)


def _mock_runner(monkeypatch, fail=False):
    import copy
    from ziwago.v2_spec import data

    snapshots = []
    documents = tiny_documents()
    monkeypatch.setattr(cli, "in_capped_job", lambda: True)
    monkeypatch.setattr(cli, "source_report", lambda: {"test_double": True})
    monkeypatch.setattr(cli, "manual_fixture_traces", lambda _seed: {"basic_transitions_pass": True})
    monkeypatch.setattr(data, "load_cached_corpus", lambda *_args: (
        {split: documents for split in ("train", "dev", "test")}, {"cache_sha256": "test-only"}))
    monkeypatch.setattr(cli, "atomic_json", lambda _path, value: snapshots.append(copy.deepcopy(value)))

    class Toy(SurfaceMarkov):
        def evaluate(self, *a, **kw):
            if fail:
                raise RuntimeError("deliberate evaluator error")
            return super().evaluate(*a, **kw)

    monkeypatch.setattr(cli, "make_model", lambda _condition, config: Toy(config))
    return snapshots


def test_runner_consumes_fit_report_and_completes_without_acceptance(monkeypatch):
    snapshots = _mock_runner(monkeypatch)
    result = cli.execute(args("--seeds", "1"))
    assert snapshots[0]["status"] == "running"
    assert snapshots[-1]["status"] == "complete"
    assert result["status"] == "complete"
    assert result["coverage"]["evaluated_cached_test_cells"] == 1
    assert result["coverage"]["fixture_evaluations"] == 10
    assert result["acceptance"]["status"] == "not_evaluated"
    assert result["training"][0]["report"]["status"] == "complete"
    assert "stack_labels_csv" not in result["training"][0]["report"]  # SurfaceMarkov double has no exporter
    probe = result["implicit_closure_probe_results"][0]
    assert probe["dataset"] == "implicit_closure_probe"
    probes = result["implicit_closure_probe_results"]
    assert [row["evaluation_mode"] for row in probes] == ["teacher_forcing", "autonomous"]
    assert probes[0]["oracle_boundary"] is True
    assert probes[1]["oracle_boundary"] is False
    assert probes[1]["target_pop_hit"] is False  # no stack depth in surface-only control
    assert "target_surface_aligned" in probes[1]
    assert probe["target_pop_opportunity"] is False  # surface-only control has no stack depth
    assert result["source_verification"]["status"] == "passed"
    assert result["sources_end"] == result["sources"]
    assert any("previous predicted STOP lemma" in item and "not boundary-head votes or gold punctuation" in item
               for item in result["deviations"])
    assert len(result["report_payload_sha256"]) == 64
    assert all("predictions" not in row.get("evaluation", {}) for row in result["records"])


def test_runner_persists_error_status_and_does_not_claim_acceptance(monkeypatch):
    snapshots = _mock_runner(monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match="deliberate"):
        cli.execute(args("--seeds", "1"))
    assert snapshots[-1]["status"] == "error"
    assert snapshots[-1]["acceptance"]["status"] == "not_evaluated"
    assert snapshots[-1]["error"]["type"] == "RuntimeError"


def test_runner_exports_once_per_fitted_frontier_group_and_attaches_metadata(monkeypatch):
    _mock_runner(monkeypatch)
    # Export scheduling only: no fixture replays or bootstrap work in this mock.
    monkeypatch.setattr(cli, "construction_fixtures", lambda: {})
    monkeypatch.setattr(cli, "summarize", lambda *_: ([], []))
    exports, models = [], []

    class ExportingToy(SurfaceMarkov):
        def export_stack_labels(self, path):
            self._require_fit()
            assert "stack_labels_csv" not in self.training_report
            exports.append(path)
            return {"path": str(path), "sha256": "ab" * 32,
                    "rows": self.training_report["records_including_EOS"], "version": self.config.version}

    def factory(_condition, config):
        model = ExportingToy(config)
        models.append(model)
        return model

    # Give ALL doubles the capability: native controls still must not export.
    monkeypatch.setattr(cli, "make_model", factory)
    parsed = args("--conditions", *CONDITIONS, "--seeds", "1", "2", "--automata", "manual", "trained",
                  "--modes", "teacher_forcing", "autonomous")
    planned = cli.planned_stack_label_paths(parsed)
    result = cli.execute(parsed)
    assert len(exports) == len(set(exports)) == len(planned)
    assert set(exports) == set(planned.values())
    assert all("stack_labels_csv" not in model.training_report for model in models)
    for group in result["training"]:
        key = (group["condition"], group["seed"], group["automaton"])
        if group["condition"] in FRONTIER_CONDITIONS:
            assert group["report"]["stack_labels_csv"] == {
                "path": str(planned[key]), "sha256": "ab" * 32, "rows": 8, "version": Config().version}
        else:
            assert "stack_labels_csv" not in group["report"]


@pytest.mark.parametrize("unsupported", [False, True])
def test_runner_never_exports_without_a_successful_fit(monkeypatch, unsupported):
    snapshots = _mock_runner(monkeypatch)

    class Unfitted:
        def fit(self, _docs):
            if unsupported:
                return {"status": "unsupported", "reason": "mock unavailable"}
            raise RuntimeError("mock fit failed")

        def export_stack_labels(self, _path):
            raise AssertionError("Must not export an unsuccessful fit")

    monkeypatch.setattr(cli, "make_model", lambda *_: Unfitted())
    if unsupported:
        result = cli.execute(args("--seeds", "1"))
        assert result["training"][0]["report"]["status"] == "unsupported"
        assert "stack_labels_csv" not in result["training"][0]["report"]
    else:
        with pytest.raises(RuntimeError, match="mock fit failed"):
            cli.execute(args("--seeds", "1"))
        assert snapshots[-1]["status"] == "error"


def test_runner_persists_exclusive_csv_export_failure(monkeypatch):
    snapshots = _mock_runner(monkeypatch)

    class CollidingExport(SurfaceMarkov):
        def export_stack_labels(self, _path):
            self._require_fit()
            raise FileExistsError("exclusive CSV already exists")

    monkeypatch.setattr(cli, "make_model", lambda _condition, config: CollidingExport(config))
    with pytest.raises(FileExistsError, match="exclusive CSV"):
        cli.execute(args("--seeds", "1"))
    assert snapshots[-1]["status"] == "error"
    assert snapshots[-1]["error"]["type"] == "FileExistsError"
    assert snapshots[-1]["records"] == []
    assert not any(row["status"] == "complete" for row in snapshots)


@pytest.mark.parametrize("section", ["source_sha256", "assets_sha256"])
def test_runner_persists_source_or_asset_drift_before_completion(monkeypatch, section):
    snapshots = _mock_runner(monkeypatch)
    before = {"source_sha256": {"module.py": "before"}, "assets_sha256": {"config.yaml": "before"}}
    after = {**before, section: {"changed_or_added": "after"}}
    reports = iter((before, after))
    monkeypatch.setattr(cli, "source_report", lambda: next(reports))
    with pytest.raises(RuntimeError, match="Sources/assets changed during run"):
        cli.execute(args("--seeds", "1"))
    final = snapshots[-1]
    assert final["status"] == "error"
    assert final["sources"] == before and final["sources_end"] == after
    assert final["source_verification"] == {"status": "failed", "changed_sections": [section]}
    assert section in final["error"]["message"]
    assert final["acceptance"]["status"] == "not_evaluated"
    assert not any(row["status"] == "complete" for row in snapshots)


def test_runner_persists_end_source_read_failure(monkeypatch):
    snapshots = _mock_runner(monkeypatch)
    calls = []

    def sources():
        calls.append(True)
        if len(calls) > 1:
            raise FileNotFoundError("source removed during run")
        return {"source_sha256": {"removed.py": "before"}}

    monkeypatch.setattr(cli, "source_report", sources)
    with pytest.raises(FileNotFoundError, match="source removed"):
        cli.execute(args("--seeds", "1"))
    assert snapshots[-1]["status"] == "error"
    assert snapshots[-1]["source_verification"]["status"] == "error"
    assert snapshots[-1]["error"]["type"] == "FileNotFoundError"
    assert snapshots[-1]["acceptance"]["status"] == "not_evaluated"


def test_checkpoint_generation_has_no_fit_or_csv_export(monkeypatch):
    from ziwago.v2_spec.model import FrontierModel

    _mock_runner(monkeypatch)

    def forbidden(*_a, **_kw):
        raise AssertionError("Checkpoint-only generation must not fit or export CSV")

    loaded = SimpleNamespace(config=Config(), fingerprint=lambda: "loaded-fingerprint",
                             generate=lambda *_a, **_kw: {"tokens": ["EOS"]},
                             fit=forbidden, export_stack_labels=forbidden)
    monkeypatch.setattr(FrontierModel, "load", staticmethod(lambda _path: loaded))
    monkeypatch.setattr(cli, "file_digest", lambda _path: "cd" * 32)
    monkeypatch.setattr(cli, "make_model", forbidden)
    parsed = args("--checkpoint", "D:/results/model.npz")
    assert cli.planned_stack_label_paths(parsed) == {}
    result = cli.execute(parsed)
    assert result["status"] == "complete"
    assert result["training"] == result["records"] == []
    assert result["generation"] == {"tokens": ["EOS"]}
    assert result["source_verification"]["status"] == "passed"
