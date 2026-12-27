"""Actual tiny Flat observation-to-plan control (synthetic corpus, no G3)."""
import copy

from test_trace_first_trainer import tiny,_corpus
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle
from tools.probes.self_education import EducationPolicy,run_self_education_cycle,build_education_plan
from ziwago.cortex.trace_first_trainer import TraceFitConfig,fit_trace_first
from ziwago.organism.trainer_handoff import data_sha256
from test_wave43_self_education import make_records,ROUTES


def test_native_observation_to_curriculum_restores_recipient(tiny,tmp_path):
    cfg=copy.deepcopy(tiny.life.cfg)
    cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    corpus=_corpus()
    path=tmp_path/"education-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    before=export_native_bundle(tiny)["export_sha256"]
    train=corpus.shard("train")
    key=train[0].key
    out=run_self_education_cycle(tiny,corpus,expected_corpus_sha256=corpus.manifest["records_sha256"],
        anchor_path=path,anchor_receipt=anchor,disposable=True,routes=("episodic","tdr"),
        diagnostic_keys=[key],policy=EducationPolicy(max_diagnostic_cases=1,diagnostic_per_family=1,
            max_diagnostic_positions=32,max_physical_ticks=256,fit_position_budget=9,max_seconds=180.),
        fit_config=TraceFitConfig(scope="decoder_only",groups=16,context_tokens=64,sequence_length=2,
                                   batch_size=2,chunk=8,max_positions=9,max_dev_positions=5,max_seconds=30.))
    assert out["report"]["source_restored"] and not out["report"]["release_permitted"]
    # Native evidence determines whether a proposal is attempted. A missing
    # event or a no-update detached fit must not be manufactured into success.
    if out["candidate"] is not None:
        assert out["report"]["status"]=="DETACHED_CANDIDATE_NOT_ACCEPTED"
        assert out["fit"]["changed_slots"]==["decoder_sll"]
        assert out["fit"]["actual_native_ticks"]==0
        assert out["fit"]["curriculum"]["selected_keys_sha256"]==data_sha256(out["plan"]["selected_keys"])
    elif out["plan"]["selected_keys"]:
        assert out["report"]["status"] in ("DETACHED_FIT_NO_LEARNING_UPDATE","DETACHED_FIT_NO_CHANGED_SLOT")
    assert out["plan"]["evidence_kind"]=="native_teacher_forced_rollback_verified"
    assert out["plan"]["diagnostic_keys"]==[key]
    assert out["atlas"]["report"]["arm_count"]==3
    assert all(r["split"]=="train" and r["case_id"]==key for r in out["atlas"]["records"])
    assert set(out["plan"]["selected_keys"]) <= {r.key for r in train}-{key}
    assert out["plan"]["selected_positions"]<=9
    deficit=out["plan"]["family_deficits"][0]
    if deficit["action"]!="PRACTICE_SUPPORTED_DEFICIT":
        assert not out["plan"]["selected_keys"]
    assert not out["plan"]["reserve_evaluated"]
    assert export_native_bundle(tiny)["export_sha256"]==before


def test_controlled_receipt_plan_is_consumed_by_actual_detached_trainer(tiny,tmp_path):
    """Software control: simulated measurement receipt + real trainer, NOT native diagnosis."""
    corpus=_corpus()
    path=tmp_path/"controlled-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    before=export_native_bundle(tiny)["export_sha256"]
    key=corpus.shard("train")[0].key
    plan=build_education_plan(corpus,make_records(corpus,[key]),
        expected_corpus_sha256=corpus.manifest["records_sha256"],routes=ROUTES,
        policy=EducationPolicy(max_diagnostic_cases=1,diagnostic_per_family=1,
                               fit_position_budget=9,max_per_family=3))
    assert plan["report"]["evidence_kind"]=="caller_supplied_records"
    assert plan["report"]["selected_keys"] and key not in plan["report"]["selected_keys"]
    # The low-fidelity fit itself is real and the native recipient stays exact.
    cfg=TraceFitConfig(scope="decoder_only",groups=16,context_tokens=64,sequence_length=2,
                       batch_size=2,chunk=8,max_positions=6,max_dev_positions=5,max_seconds=30.)
    original,candidate,fit=fit_trace_first(tiny,corpus,anchor_path=path,anchor_receipt=anchor,
                                          config=cfg,curriculum=plan["curriculum"])
    assert fit["status"]=="NOT_ACCEPTED" and fit["changed_slots"]==["decoder_sll"]
    assert fit["curriculum"]["selected_keys_sha256"]==data_sha256(plan["report"]["selected_keys"])
    assert candidate["source_export_sha256"]==original["export_sha256"]
    assert not fit["retention_tested"] and not fit["reserve_evaluated"]
    assert export_native_bundle(tiny)["export_sha256"]==before
