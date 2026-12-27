"""Small deterministic contract controls; fixtures are not biological evidence."""
import copy
from hashlib import sha256
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.probes.causal_context_atlas import (
    ContextCase, PROTOCOL, analyze_context_atlas, capture_native_context_atlas,
    intervention_arms, intervention_arguments, neurotrust_screen,
)

ROUTES = ("readout", "tdr")
ARMS = intervention_arms(ROUTES)


def records(family="f0", split="train", case="c0", offset=0):
    out = []
    for arm, nll in zip(ARMS, (2., 3., 1., 4.)):
        rows = [
            {"position": 0, "target": 7, "kind": "content", "eventful": True,
             "candidate_miss": False, "correct": True, "status": "scored",
             "nll": nll+offset, "ticks": [12,13]},
            {"position": 1, "target": 9, "kind": "eos", "eventful": True,
             "candidate_miss": False, "correct": False, "status": "scored",
             "nll": 5., "ticks": [14,15]},
        ]
        out.append({"case_id": case, "family_id": family, "split": split,
                    "case_sha256": "c"*64, "stimulus_sha256": sha256(case.encode()).hexdigest(), "anchor_sha256": "a"*64,
                    "restored_sha256": "a"*64, "runtime_source_sha256": "b"*64,
                    "tokenizer_sha256": "d"*64, "protocol": PROTOCOL,
                    "start_tick": 10, "physical_ticks": 5, "rows": rows,
                    "disabled": list(arm)})
    return out


class AtlasTests(unittest.TestCase):
    def test_interventions_and_exact_factorial(self):
        self.assertEqual(len(intervention_arms()), 11)
        self.assertEqual(intervention_arguments(("episodic","tdr","ca3")),
                         {"ablation":{"hippo_pool":True,"ca3":True},"use_tdr":False})
        report = analyze_context_atlas(records(),routes=ROUTES)
        _, readout, tdr, pair = report["overall"]
        self.assertEqual(readout["content"]["vs_baseline"]["paired_mean_delta_nll"],1.)
        self.assertEqual(tdr["content"]["vs_baseline"]["paired_mean_delta_nll"],-1.)
        self.assertEqual(pair["content"]["pair_interaction"]["paired_mean_delta_nll"],2.)
        self.assertEqual(pair["eos"]["pair_interaction"]["paired_mean_delta_nll"],0.)
        self.assertFalse(report["release_permitted"])
        self.assertEqual(report["evidence_kind"],"caller_supplied_records")
        self.assertEqual(report["records_sha256"],
                         analyze_context_atlas(list(reversed(records())),routes=ROUTES)["records_sha256"])

    def test_eventless_is_not_zero_loss_and_pairs_use_common_support(self):
        r = records()
        r[1]["rows"][0].update(eventful=False, correct=None, nll=None, status="no_mesh_event")
        report = analyze_context_atlas(r,routes=ROUTES)
        r1 = report["overall"][1]["content"]
        self.assertEqual(r1["coverage"],0)
        self.assertIsNone(r1["conditional_nll"])
        self.assertIsNone(r1["conditional_top1"])
        self.assertIsNone(r1["vs_baseline"]["paired_mean_delta_nll"])
        self.assertEqual(r1["vs_baseline"]["lost_events_vs_baseline"],1)
        self.assertIsNone(report["overall"][-1]["content"]["pair_interaction"]["paired_mean_delta_nll"])
        self.assertEqual(report["overall"][1]["eos"]["coverage"],1)
        r[1]["rows"][0]["nll"] = 0
        with self.assertRaisesRegex(ValueError,"Eventless"):
            analyze_context_atlas(r,routes=ROUTES)

    def test_fail_closed(self):
        for kind in ("missing","duplicate","anchor","restore","target","clock","nonfinite","reserve","family","stimulus"):
            r = records()
            if kind=="missing": r.pop()
            elif kind=="duplicate": r.append(copy.deepcopy(r[0]))
            elif kind=="anchor": r[1].update(anchor_sha256="e"*64,restored_sha256="e"*64)
            elif kind=="restore": r[1]["restored_sha256"]="e"*64
            elif kind=="target": r[1]["rows"][0]["target"]=8
            elif kind=="clock": r[1]["rows"][1]["ticks"]=[15]
            elif kind=="nonfinite": r[1]["rows"][0]["nll"]=float("nan")
            elif kind=="reserve": r[1]["split"]="reserve"
            elif kind=="family": r += records(family="f0",split="development",case="c1")
            elif kind=="stimulus":
                other=records(family="f1",split="development",case="c1")
                for t in other: t["stimulus_sha256"]=r[0]["stimulus_sha256"]
                r += other
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                analyze_context_atlas(r,routes=ROUTES)

    def test_tick_deltas_not_claimed_equal(self):
        r=records()
        r[1]["physical_ticks"]=6
        r[1]["rows"][1]["ticks"].append(16)
        out=analyze_context_atlas(r,routes=ROUTES)["overall"][1]
        self.assertEqual(out["physical_ticks_delta"],1)
        self.assertEqual(out["equal_tick_schedule_cases"],0)

    def test_train_families_only_screen(self):
        r=sum([records(family=f"f{i}",case=f"c{i}") for i in range(3)],[])
        dev=records(family="dev",split="development",case="dev")
        dev[1]["rows"][0]["nll"]=0.01
        r.extend(dev)
        report=analyze_context_atlas(r,routes=ROUTES)
        screen=neurotrust_screen(report)
        self.assertEqual([x["status"] for x in screen["routes"]],
                         ["retain_route_hypothesis","candidate_for_bounded_gain_experiment"])
        self.assertFalse(screen["gate_applied"])
        self.assertEqual([(s["split"],s["case_count"]) for s in report["splits"]],
                         [("train",3),("development",1)])
        r[1]["rows"][0].update(eventful=False, correct=None, nll=None, status="no_mesh_event")
        report=analyze_context_atlas(r,routes=ROUTES)
        self.assertEqual(neurotrust_screen(report)["routes"][0]["status"],"inconclusive")


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.anchor = {"runtime_sha256":"a"*64, "runtime_source_sha256":"b"*64,
                       "tokenizer_sha256":"d"*64,"physical_tick":10}
        self.receipt={"anchor":self.anchor}
        self.current_checks=0
        self.calls=[]
        self.core=SimpleNamespace(
            life=SimpleNamespace(cfg=SimpleNamespace(language_full_window=True)),
            spiking_language_loop=SimpleNamespace(token_to_col={7:0,9:1}),
            dendritic_plateau_readout=SimpleNamespace(max_pos=3),
            eos_token_id=9, evaluation_context=nullcontext, encode_text=lambda x:[7],
            teacher_forced_likelihood=self.teacher)
        self.case=ContextCase("c","f","prompt","response","train")

    def preflight(self,*args):
        return {"anchor":self.anchor,"status":"EXACT_ANCHOR_VERIFIED",
                "restore_verified":True,"original_restored":True,"file_sha256":"f"*64}

    def current(self,*args):
        self.current_checks+=1

    def teacher(self,prompt,reference,**kwargs):
        self.calls.append(kwargs)
        return {"available":True,"start_physical_tick":10,"measured_physical_ticks":5,
                "ablation":kwargs["ablation"],"use_tdr":kwargs["use_tdr"],
                "token_rank_trace":[{"position":0,"gold_token_id":7,"mesh_event_available":True,
                    "decision_status":"scored","target_in_mesh_vocabulary":True,"correct_top1":True,
                    "target_nll":1.,"physical_tick_ids":[12,13]}],
                "termination":{"available":True,"position":1,"target_token":9,
                    "decision_available":False,"decision_status":"no_mesh_event","candidate_miss":False,
                    "correct":None,"target_nll":None,"physical_tick_ids":[14,15]}}

    def capture(self,**kwargs):
        with patch("tools.probes.causal_context_atlas._anchor_api",return_value=(self.preflight,self.current)):
            return capture_native_context_atlas(self.core,[self.case],anchor_path="private",
                                                anchor_receipt=self.receipt,routes=ROUTES,**kwargs)

    def test_adapter_uses_existing_seam_and_checks_each_rollback(self):
        out=self.capture(disposable=True)
        self.assertEqual(len(self.calls),4)
        self.assertEqual(self.current_checks,10)
        self.assertTrue(all(c["native_trace_diagnostics"] for c in self.calls))
        self.assertFalse(self.calls[2]["use_tdr"])
        self.assertEqual(out["report"]["physical_ticks_including_prefill"],20)
        self.assertTrue(out["report"]["source_restored"])
        self.assertFalse(out["report"]["production_route_parity_verified"])
        self.assertNotIn("prompt",out["records"][0])

    def test_budgets_and_disposable(self):
        with self.assertRaisesRegex(ValueError,"disposable"): self.capture()
        with self.assertRaisesRegex(ValueError,"position"): self.capture(disposable=True,max_positions=7)
        self.assertEqual(self.calls,[])
        with self.assertRaisesRegex(ValueError,"tick budget"): self.capture(disposable=True,max_physical_ticks=5)
        self.assertEqual(len(self.calls),2)

    def test_failed_arm_still_checks_exact_state(self):
        def fail(*args,**kw):
            raise RuntimeError("native error")
        self.core.teacher_forced_likelihood=fail
        with self.assertRaisesRegex(RuntimeError,"native error"): self.capture(disposable=True)
        self.assertEqual(self.current_checks,3)


if __name__=="__main__":
    unittest.main()
