"""Offline classification and native ledger receipt checks; no native run."""
import json, math, sys, unittest
from pathlib import Path
from probe import classify

class Classification(unittest.TestCase):
    def test_complete_and_failure_classes(self):
        for seq,fin,exp in (([1,2,9],"learned_eos","exact_content_then_eos"),([9],"learned_eos","immediate_eos"),
            ([1,9],"learned_eos","premature_eos"),([1,2,3,9],"learned_eos","overlong_eos"),
            ([3,9],"learned_eos","wrong_content_eos"),([1],"no_mesh_event","eventless"),([1,2,3,4],"token_budget","token_budget")):
            with self.subTest(seq=seq):self.assertEqual(classify(seq,[1,2],9,fin),exp)
    def test_reject_invalid_eos(self):
        for seq,fin in (([9],"token_budget"),([1,9,2],"learned_eos"),([9,9],"learned_eos"),([],"learned_eos")):
            with self.subTest(seq=seq),self.assertRaises(ValueError):classify(seq,[1,2],9,fin)

def audit(rows):
    by_stage={}
    for r in rows:by_stage.setdefault(r["stage"],[]).append(r)
    panel=by_stage["panel"][0];eos=panel["eos"]
    cases={c["id"]:c for c in panel["cases"]}
    checks=0
    for s in ("train","heldout"):
        for fam in ("A","B"):
            a,b=(cases[f"{s}-{fam}-{role}"] for role in ("STOP","CONTINUE"))
            assert len(a["content"])==1 and len(b["content"])==2 and a["content"]==b["content"][:1]
            assert a["other"]==b["content"][1] and a["stimulus"]!=b["stimulus"];checks+=1
    for w in by_stage.get("train_wave",[]):
        for r in w["rows"]:
            t=r["native_train_receipt"];c=cases[r["case"]]
            assert c["split"]=="train" and r["native_credit_receipt_match"] and r["vocab"]==50257
            expected=c["content"]+[eos]
            assert r["prefix"]==expected[:r["position"]] and r["target"]==expected[r["position"]]
            assert t["target_token_id"]==r["target"] and t["prefix_ids"]==r["prefix"]
            assert t["mesh_event_available"]==r["eventful"]
            if r["eventful"]:
                assert t["loss_status"]=="scored" and math.isclose(t["loss"],r["nll"],abs_tol=1e-5)
                assert t["predicted_before_update"]==r["argmax"]
            else:assert t["loss_status"]=="eventless" and r["nll"] is None
            checks+=1
    for t in by_stage.get("teacher_readonly",[]):
        c=cases[t["case"]];native=t["native_trace"]
        assert t["restored"] and len(t["rows"])==len(c["content"])+1
        for r,n in zip(t["rows"][:-1],native):
            assert r["position"]==n["position"] and r["target"]==n["gold_token_id"]
            assert r["tick_ids"]==n["physical_tick_ids"] and r["eventful"]==n["mesh_event_available"]
            if r["eventful"]:
                assert r["rank"]==n["target_rank_in_evaluated_distribution"]
                assert math.isclose(r["nll"],n["target_nll"],abs_tol=1e-5)
                assert r["argmax"]==n["predicted_token_id"]
            checks+=1
        r=t["rows"][-1];n=t["native_termination"]
        assert r["target"]==n["target_token"]==eos and r["position"]==n["position"]
        assert r["eventful"]==n["decision_available"] and r["tick_ids"]==n["physical_tick_ids"]
        if r["eventful"]:
            assert math.isclose(r["nll"],n["target_nll"],abs_tol=1e-5)
            assert math.isclose(r["margin"],n["raw_eos"]["eos_margin"],abs_tol=1e-6)
        checks+=1
    for f in by_stage.get("free",[]):
        c=cases[f["case"]];seq=[];logs=[]
        assert f["restored"] and len(set(f["selected_call_indices"]))==len(f["selected_call_indices"])
        for j in f["selected_call_indices"]:
            r=f["rows"][j]
            assert r["prefix"]==seq
            if r["eventful"]:
                token=f["selected"][len(seq)]
                assert token in r["top"][:f["width"]]
                logs.append(r["top_logp"][r["top"].index(token)]);seq.append(token)
        assert seq==f["selected"]
        assert f["surface"]==[x for x in seq if x!=eos]
        assert math.isclose(sum(logs),f["selected_logp_sum"],abs_tol=1e-6)
        assert classify(seq,c["content"],eos,f["finish"])==f["classification"]
        if f["vte"]:
            winner=min(f["vte"],key=lambda x:(x["combined_selection_score_raw"],x["trajectory_idx"]))
            assert math.isclose(sum(logs)/max(1,len(seq))**.7,winner["sequence_normalized_score_raw"],abs_tol=1e-6)
            assert winner["beam_finish_reason"]==f["finish"]
        checks+=1
    return checks
if __name__=="__main__":
    if len(sys.argv)>1:
        rows=[json.loads(line) for p in sys.argv[1:] for line in Path(p).read_text().splitlines() if line.strip()]
        print(f"{audit(rows)} native receipt cross-checks passed")
    unittest.main(argv=[sys.argv[0]])
