"""Deterministic controls for gain policy, not evidence of organism quality."""
from copy import deepcopy
from hashlib import sha256
import unittest
from unittest.mock import patch

from tools.probes.causal_context_atlas import analyze_context_atlas, ContextCase
from test_wave41_context_atlas import records as atlas_records, ROUTES
from tools.probes.neurotrust_calibration import (
    GainPolicy, PROTOCOL, UNITY, inspect_gain_trials, profiles_from_atlas,
    select_train_profile, review_development, run_neurotrust_calibration,
)
from ziwago.cognition.language.source_reliability import validate_source_gains

READOUT = dict(UNITY,readout=.875)
TDR = dict(UNITY,tdr=1.125)
PROFILES = [dict(UNITY),READOUT,TDR]


def fixture(split="train", profiles=PROFILES, families=3):
    out=[]
    for i in range(families):
        case=f"{split}-{i}"
        for profile in profiles:
            effective=[r for r,g in profile.items() if g!=1.]
            evidence={"schema":"ziwago.mesh_source_reliability.v1",
                      "status":"experimental_bounded_cue_gain","source_gains":dict(profile),
                      "cue_norms_after_gain":dict(profile),"active_sources":list(UNITY),
                      "effective_nonunit_sources":effective,"gate_applied":bool(effective),
                      "decoder_logit_path":False}
            nll=2. if not effective else (1.7 if effective[0]=="readout" else 1.8)
            rows=[{"position":0,"kind":"content","target":7,"eventful":True,"correct":True,
                   "nll":nll,"candidate_miss":False,"status":"scored","ticks":[12,13],
                   "source_reliability":deepcopy(evidence)},
                  {"position":1,"kind":"eos","target":9,"eventful":True,"correct":True,
                   "nll":.5,"candidate_miss":False,"status":"scored","ticks":[14,15],
                   "source_reliability":deepcopy(evidence)}]
            out.append({"case_id":case,"family_id":case,"split":split,"case_sha256":sha256(case.encode()).hexdigest(),
                        "stimulus_sha256":sha256((case+"prompt").encode()).hexdigest(),
                        "anchor_sha256":"a"*64,"restored_sha256":"a"*64,
                        "runtime_source_sha256":"b"*64,"tokenizer_sha256":"c"*64,
                        "protocol":PROTOCOL,"start_tick":10,"physical_ticks":5,
                        "source_gains":dict(profile),"rows":rows})
    return out


class GainTests(unittest.TestCase):
    def test_strict_profile_bounds_and_no_alias(self):
        for bad in ({},dict(UNITY,ca3=0),dict(UNITY,ca3=True),dict(UNITY,ca3=float("nan")),
                    dict(UNITY,ca3=1.26),dict(UNITY,extra=1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_source_gains(bad)
        self.assertIsNot(validate_source_gains(UNITY),UNITY)

    def test_atlas_only_nominates_bounded_trials(self):
        records=[]
        for i in range(3):
            records+=atlas_records(family=f"f{i}",case=f"c{i}")
        report=analyze_context_atlas(records,routes=ROUTES)
        profiles=profiles_from_atlas(report)
        self.assertEqual(profiles,[UNITY,dict(UNITY,readout=1.125),dict(UNITY,tdr=.875)])

    def test_train_selection_and_disjoint_dev_gate(self):
        train=inspect_gain_trials(fixture(),PROFILES,split="train")
        self.assertEqual(select_train_profile(train)["selected_gains"],READOUT)
        dev=inspect_gain_trials(fixture("development",[UNITY,READOUT],2),[UNITY,READOUT],split="development")
        result=review_development(train,dev)
        self.assertEqual(result["status"],"DEVELOPMENT_CANDIDATE_NOT_RELEASED")
        self.assertFalse(result["release_permitted"])
        self.assertFalse(result["gate_installed"])
        self.assertFalse(result["free_generation_verified"])
        self.assertEqual(train["evidence_kind"],"caller_supplied_records")
        with self.assertRaises(ValueError):
            select_train_profile(dev)

    def test_independent_guards(self):
        for reason in ("eos_nll_regression","content_incomplete_common_events",
                       "physical_tick_cost","no_effective_content_cue","content_correctness_regression",
                       "content_candidate_miss_regression"):
            r=fixture()
            x=r[1]
            if reason=="eos_nll_regression": x["rows"][1]["nll"]=.8
            elif reason=="content_incomplete_common_events":
                x["rows"][0].update(eventful=False,correct=None,nll=None,status="no_mesh_event")
            elif reason=="physical_tick_cost":
                x["physical_ticks"]=7; x["rows"][1]["ticks"] += [16,17]
            elif reason=="no_effective_content_cue":
                e=x["rows"][0]["source_reliability"]
                e["cue_norms_after_gain"]["readout"]=0
                e.update(active_sources=[r for r in UNITY if r!="readout"],
                         effective_nonunit_sources=[],gate_applied=False)
            elif reason=="content_correctness_regression": x["rows"][0]["correct"]=False
            elif reason=="content_candidate_miss_regression":
                x["rows"][0].update(candidate_miss=True,correct=False)
            report=inspect_gain_trials(r,PROFILES,split="train")
            first=report["comparisons"][0]
            self.assertFalse(first["eligible"])
            self.assertIn(reason,first["families"][0]["rejection_reasons"])
            self.assertEqual(select_train_profile(report)["selected_gains"],TDR)

    def test_fail_closed_and_no_dev_search(self):
        train=inspect_gain_trials(fixture(),PROFILES,split="train")
        for reason in ("missing","source","target","cue","split"):
            r=fixture()
            if reason=="missing": r.pop()
            elif reason=="source": r[1]["runtime_source_sha256"]="f"*64
            elif reason=="target": r[1]["rows"][0]["target"]=8
            elif reason=="cue": r[1]["rows"][0]["source_reliability"]["gate_applied"]=False
            elif reason=="split": r[1]["split"]="reserve"
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                inspect_gain_trials(r,PROFILES,split="train")
        dev=inspect_gain_trials(fixture("development",PROFILES,2),PROFILES,split="development")
        with self.assertRaises(ValueError):
            review_development(train,dev)
        dev=inspect_gain_trials(fixture("development",[UNITY,TDR],2),[UNITY,TDR],split="development")
        with self.assertRaises(ValueError):
            review_development(train,dev)
        dev=inspect_gain_trials(fixture("development",[UNITY,READOUT],2),[UNITY,READOUT],split="development")
        dev["stimulus_sha256"][0]=train["stimulus_sha256"][0]
        with self.assertRaises(ValueError):
            review_development(train,dev)

    def test_development_negative_result_and_insufficient_families(self):
        train=inspect_gain_trials(fixture(),PROFILES,split="train")
        r=fixture("development",[UNITY,READOUT],2)
        r[1]["rows"][1]["nll"]=5.
        dev=inspect_gain_trials(r,[UNITY,READOUT],split="development")
        result=review_development(train,dev)
        self.assertEqual(result["status"],"DEVELOPMENT_REJECTED")
        self.assertFalse(result["release_permitted"])
        short=inspect_gain_trials(fixture(families=2),PROFILES,split="train")
        self.assertIsNone(select_train_profile(short)["selected_gains"])


    def test_orchestrator_frozen_dev_trial_and_shared_budgets(self):
        atlas_rows=sum([atlas_records(family=f"f{i}",case=f"c{i}") for i in range(3)],[])
        atlas={"report":analyze_context_atlas(atlas_rows,routes=ROUTES),"records":atlas_rows}
        train=[ContextCase("t","ft","prompt","response","train")]
        dev=[ContextCase("d","fd","different","response","development")]
        calls=[]
        def capture(core,cases,profiles,**kwargs):
            split=cases[0].split
            calls.append((split,deepcopy(profiles),kwargs["max_positions"],kwargs["max_physical_ticks"]))
            rows=fixture(split,profiles,3 if split=="train" else 2)
            if split=="development":
                rows[1]["rows"][1]["nll"]=99.
            return {"report":inspect_gain_trials(rows,profiles,split=split),"records":rows}
        with patch("tools.probes.neurotrust_calibration._anchor_api",return_value=(None,lambda *a:None)), \
             patch("tools.probes.neurotrust_calibration._prepare"), \
             patch("tools.probes.neurotrust_calibration.capture_native_context_atlas",return_value=atlas), \
             patch("tools.probes.neurotrust_calibration.capture_native_gain_trials",side_effect=capture):
            out=run_neurotrust_calibration(None,train,dev,anchor_path="private",anchor_receipt={},
                                            disposable=True,max_positions=100,max_physical_ticks=500)
        self.assertEqual([x[0] for x in calls],["train","development"])
        self.assertEqual(calls[1][1],[UNITY,out["selected_gains"]])
        self.assertLess(calls[1][2],calls[0][2])
        self.assertLess(calls[1][3],calls[0][3])
        self.assertEqual(out["status"],"DEVELOPMENT_REJECTED")
        self.assertFalse(out["gate_installed"])
        self.assertFalse(out["reserve_evaluated"])

    def test_orchestrator_abstains_without_hypothesis(self):
        rows=atlas_records()
        atlas={"report":analyze_context_atlas(rows,routes=ROUTES),"records":rows}
        train=[ContextCase("t","ft","prompt","response","train")]
        dev=[ContextCase("d","fd","different","response","development")]
        with patch("tools.probes.neurotrust_calibration._anchor_api",return_value=(None,lambda *a:None)), \
             patch("tools.probes.neurotrust_calibration._prepare"), \
             patch("tools.probes.neurotrust_calibration.capture_native_context_atlas",return_value=atlas), \
             patch("tools.probes.neurotrust_calibration.capture_native_gain_trials") as capture:
            out=run_neurotrust_calibration(None,train,dev,anchor_path="private",anchor_receipt={},
                                            disposable=True)
        capture.assert_not_called()
        self.assertEqual(out["status"],"NO_SUPPORTED_ROUTE_HYPOTHESIS")
        self.assertIsNone(out["development"])

if __name__=="__main__":
    unittest.main()
