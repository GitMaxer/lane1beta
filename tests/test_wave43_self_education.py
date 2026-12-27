"""Wave43 deterministic program controls, not evidence of language improvement."""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.prepare_trace_corpus import synthetic_rows
from tools.probes.causal_context_atlas import (
    ContextCase, PROTOCOL, _digest, analyze_context_atlas, intervention_arms,
)
from tools.probes.self_education import (
    EducationPolicy, build_education_plan, choose_diagnostic_keys,
    review_education_feedback, run_self_education_cycle,
)
from ziwago.cognition.language import trace_corpus as tc

ROUTES=("readout","tdr")
ARMS=intervention_arms(ROUTES,include_pairs=False)


def encode(text):
    return [int.from_bytes(sha256(w.encode()).digest()[:4],"big")%30000 for w in text.split()]


def corpus_fixture(ambiguous=False):
    rows=list(synthetic_rows(5))
    for i,r in enumerate(rows):
        r["split"]=("train","train","train","dev","reserve")[i//4]
        if ambiguous and i<4:r["acceptable_responses"]=["Unknown alternative."]
    return tc.compile_records(rows,encode,tokenizer_sha256="a"*64)


def make_records(corpus, keys, *, eventless=False, healthy=False):
    index={r.key:r for r in corpus.records}
    rows=[]
    for key in keys:
        case=index[key]
        targets=case.teacher.answer_ids+(tc.EOS_ID,)
        ctx=ContextCase(case.key,case.component_id,case.raw.prompt,case.response,"train")
        for arm in ARMS:
            trace=[]
            for i,target in enumerate(targets):
                stop=i==len(targets)-1
                observed=not(eventless and i==0)
                correct=(healthy or stop) if observed else None
                nll=(.2 if healthy or stop else 2.) if observed else None
                if arm and observed:nll+=.1
                trace.append({"position":i,"target":target,"kind":"eos" if stop else "content",
                              "eventful":observed,"candidate_miss":False,"correct":correct,"nll":nll,
                              "status":"scored" if observed else "no_mesh_event","ticks":[12+i]})
            rows.append({"case_id":key,"case_sha256":_digest(vars(ctx)),
                         "stimulus_sha256":_digest(case.raw.prompt_ids),"family_id":case.component_id,
                         "split":"train","anchor_sha256":"b"*64,"restored_sha256":"b"*64,
                         "runtime_source_sha256":"c"*64,"tokenizer_sha256":"a"*64,
                         "protocol":PROTOCOL,"disabled":list(arm),"start_tick":10,
                         "physical_ticks":len(trace)+1,"rows":trace})
    return rows


class EducationTests(unittest.TestCase):
    def setUp(self):
        self.corpus=corpus_fixture()
        self.sha=self.corpus.manifest["records_sha256"]
        self.train=self.corpus.shard("train")
        self.policy=EducationPolicy(max_diagnostic_cases=3,diagnostic_per_family=1,
                                    fit_position_budget=6,max_per_family=1,max_candidates=6)
        self.keys=choose_diagnostic_keys(self.corpus,expected_corpus_sha256=self.sha,
                                         routes=ROUTES,policy=self.policy)

    def plan(self,rows,policy=None):
        return build_education_plan(self.corpus,rows,expected_corpus_sha256=self.sha,
                                    routes=ROUTES,policy=self.policy if policy is None else policy)

    def test_exact_train_family_balanced_budgeted_selection(self):
        index={r.key:r for r in self.train}
        self.assertEqual(len(self.keys),3)
        self.assertEqual(len({index[k].component_id for k in self.keys}),3)
        rows=make_records(self.corpus,self.keys)
        plan=self.plan(rows);p=plan["report"]
        self.assertEqual(p["status"],"READY_DETACHED_FIT")
        self.assertFalse(p["release_permitted"])
        self.assertFalse(p["reserve_evaluated"])
        self.assertFalse(p["development_used_for_selection"])
        self.assertEqual(p["evidence_kind"],"caller_supplied_records")
        self.assertTrue(p["selected_keys"])
        self.assertLessEqual(p["selected_positions"],6)
        self.assertFalse(set(self.keys)&set(p["selected_keys"]))
        self.assertTrue(set(p["selected_keys"])<=set(index))
        self.assertEqual(len({index[k].component_id for k in p["selected_keys"]}),len(p["selected_keys"]))
        selected,receipt=tc.select_curriculum(**plan["curriculum"]["options"],
                                              candidates=plan["curriculum"]["candidates"])
        self.assertEqual(list(c.key for c in selected),p["selected_keys"])
        self.assertEqual(receipt,p["selection"])
        self.assertEqual(self.plan(list(reversed(rows)))["report"],p)

    def test_eventless_is_not_training_error_and_healthy_abstains(self):
        p=self.plan(make_records(self.corpus,self.keys,eventless=True))["report"]
        self.assertEqual(p["status"],"NO_SUPPORTED_LEARNING_DEFICIT")
        self.assertEqual(p["selected_keys"],[])
        self.assertTrue(all(f["action"]=="DIAGNOSE_COVERAGE_OR_LABELS" for f in p["family_deficits"]))
        self.assertTrue(all("content_event_coverage_gap" in f["reasons"] for f in p["family_deficits"]))
        healthy=self.plan(make_records(self.corpus,self.keys,healthy=True))["report"]
        self.assertTrue(all(f["action"]=="NO_MEASURED_DEFICIT" for f in healthy["family_deficits"]))
        self.assertEqual(healthy["selected_keys"],[])

    def test_canonical_ambiguity_is_not_semantic_failure(self):
        corpus=corpus_fixture(ambiguous=True);sha=corpus.manifest["records_sha256"]
        key=next(r.key for r in corpus.shard("train") if len(r.teacher.acceptable_ids)>1)
        plan=build_education_plan(corpus,make_records(corpus,[key]),expected_corpus_sha256=sha,routes=ROUTES)
        f=plan["report"]["family_deficits"][0]
        self.assertIn("ambiguous_acceptable_responses",f["reasons"])
        self.assertEqual(f["action"],"DIAGNOSE_COVERAGE_OR_LABELS")
        self.assertIsNone(plan["curriculum"])

    def test_refuse_split_digest_target_identity_and_budget_drift(self):
        for split in ("dev","reserve"):
            k=self.corpus.shard(split)[0].key
            with self.assertRaises(ValueError):
                choose_diagnostic_keys(self.corpus,expected_corpus_sha256=self.sha,routes=ROUTES,keys=[k])
            with self.assertRaises(ValueError):
                self.plan(make_records(self.corpus,[k]))
        for reason in ("case_hash","stimulus","family","target","tokenizer","missing","split"):
            rows=make_records(self.corpus,self.keys)
            if reason=="case_hash":
                for r in rows:r["case_sha256"]="f"*64
            elif reason=="stimulus":
                for r in rows[:len(ARMS)]:r["stimulus_sha256"]="f"*64
            elif reason=="family":
                for r in rows[:len(ARMS)]:r["family_id"]="f"*64
            elif reason=="target":
                for r in rows:r["rows"][0]["target"]=tc.EOS_ID-1
            elif reason=="tokenizer":
                for r in rows:r["tokenizer_sha256"]="f"*64
            elif reason=="missing":rows.pop()
            elif reason=="split":
                for r in rows:r["split"]="development"
            with self.subTest(reason=reason), self.assertRaises(ValueError):self.plan(rows)
        with self.assertRaisesRegex(ValueError,"digest"):
            build_education_plan(self.corpus,make_records(self.corpus,self.keys),
                expected_corpus_sha256="f"*64,routes=ROUTES)
        with self.assertRaisesRegex(ValueError,"bounds"):
            self.plan(make_records(self.corpus,self.keys),EducationPolicy(max_physical_ticks=1))

    def test_unmeasured_families_no_train_and_insufficient_budget(self):
        p=self.plan(make_records(self.corpus,self.keys[:1]),
                    EducationPolicy(fit_position_budget=1))["report"]
        self.assertEqual(p["status"],"NO_BUDGETED_TRAIN_TASKS")
        self.assertEqual(p["unassessed_train_families"],2)
        self.assertEqual(p["selected_keys"],[])

    def test_feedback_requires_same_train_cases_and_source_not_same_weights(self):
        before=make_records(self.corpus,self.keys)
        after=make_records(self.corpus,self.keys,healthy=True)
        for r in after:r.update(anchor_sha256="d"*64,restored_sha256="d"*64)
        out=review_education_feedback(self.corpus,before,after,expected_corpus_sha256=self.sha,routes=ROUTES)
        self.assertTrue(all(f["content"]["contrast"]["paired_mean_delta_nll"]<0 for f in out["families"]))
        self.assertTrue(all(f["next_action"]=="REASSESS_REMAINING_DEFICIT" for f in out["families"]))
        self.assertFalse(out["learning_causality_verified"])
        self.assertFalse(out["release_permitted"])
        with self.assertRaisesRegex(ValueError,"matched"):
            review_education_feedback(self.corpus,before,after[:len(ARMS)],expected_corpus_sha256=self.sha,routes=ROUTES)

    def test_runner_fresh_native_receipt_and_frozen_detached_curriculum(self):
        records=make_records(self.corpus,self.keys)
        report=analyze_context_atlas(records,routes=ROUTES,include_pairs=False)
        report.update(evidence_kind="native_teacher_forced_rollback_verified",source_restored=True,
                      physical_ticks_including_prefill=sum(r["physical_ticks"] for r in records))
        atlas={"report":report,"records":records}
        core=SimpleNamespace(tokenizer_sha256="a"*64,eos_token_id=tc.EOS_ID,
                             evaluation_context=nullcontext,encode_text=encode)
        anchor={"anchor":{"runtime_sha256":"b"*64,"runtime_source_sha256":"c"*64}}
        checks=[]
        @dataclass(frozen=True)
        class Config:
            scope:str="decoder_only"
            annotated_input:bool=False
            epochs:int=1
            max_positions:int=1000
            max_dev_positions:int=1000
            max_seconds:float=500.
            def validate(self):pass
        def fit(core,corpus,*,config,curriculum,**kw):
            chosen,_=tc.select_curriculum(candidates=curriculum["candidates"],**curriculum["options"])
            keys=[c.key for c in chosen]
            self.assertTrue(keys)
            self.assertFalse(set(keys)&set(self.keys))
            self.assertLessEqual(config.max_positions,6)
            self.assertLessEqual(config.max_dev_positions,self.policy.max_development_positions)
            self.assertLess(config.max_seconds,500.)
            return {"original":{"runtime_sha256":"b"*64},"export_sha256":"e"*64}, {"original":{"runtime_sha256":"b"*64},"source_export_sha256":"e"*64},{
                "status":"NOT_ACCEPTED","scope":"decoder_only","input_mode":"raw_text_only",
                "actual_native_ticks":0,"reserve_evaluated":False,"retention_tested":False,
                "assimilation_claimed":False,"corpus_records_sha256":self.sha,
                "original_runtime_sha256":"b"*64,"curriculum":{
                "selected_records":len(keys),"selected_keys_sha256":_digest(keys)},
                "attempted_positions":config.max_positions,"accepted_eventful_positions":1,"updates":1,"changed_slots":["decoder_sll"]}
        with (patch("tools.probes.self_education._anchor_api",return_value=(None,lambda *a:checks.append(1))),
             patch("tools.probes.self_education._fit_api",return_value=(Config,fit,_digest)),
             patch("tools.probes.self_education.capture_native_context_atlas",return_value=atlas) as capture):
            out=run_self_education_cycle(core,self.corpus,expected_corpus_sha256=self.sha,
                anchor_path="private",anchor_receipt=anchor,disposable=True,routes=ROUTES,
                diagnostic_keys=self.keys,policy=self.policy,fit_config=Config())
            self.assertEqual(out["report"]["status"],"DETACHED_CANDIDATE_NOT_ACCEPTED")
            self.assertTrue(out["report"]["native_reassessment_required"])
            self.assertFalse(out["report"]["release_permitted"])
            self.assertEqual([c.case_id for c in capture.call_args.args[1]],sorted(self.keys))
            self.assertGreaterEqual(len(checks),4)
            with self.assertRaisesRegex(ValueError,"one-epoch"):
                run_self_education_cycle(core,self.corpus,expected_corpus_sha256=self.sha,
                    anchor_path="private",anchor_receipt=anchor,disposable=True,routes=ROUTES,
                    diagnostic_keys=self.keys,policy=self.policy,fit_config=Config(epochs=2))
            with patch("tools.probes.self_education._fit_api",return_value=(
                    Config,lambda *a,**kw: (_ for _ in ()).throw(RuntimeError("No learning-bearing update")),_digest)):
                negative=run_self_education_cycle(core,self.corpus,expected_corpus_sha256=self.sha,
                    anchor_path="private",anchor_receipt=anchor,disposable=True,routes=ROUTES,
                    diagnostic_keys=self.keys,policy=self.policy,fit_config=Config())
            self.assertEqual(negative["report"]["status"],"DETACHED_FIT_NO_LEARNING_UPDATE")
            self.assertIsNone(negative["candidate"])
            self.assertIsNone(negative["fit"])
            atlas["report"]["evidence_kind"]="caller_supplied_records"
            with self.assertRaisesRegex(ValueError,"provenance"):
                run_self_education_cycle(core,self.corpus,expected_corpus_sha256=self.sha,
                    anchor_path="private",anchor_receipt=anchor,disposable=True,routes=ROUTES,
                    diagnostic_keys=self.keys,policy=self.policy,fit_config=Config())


if __name__=="__main__":
    unittest.main()
