"""Audit actual physiological SWR event binding and local readout updates."""
import argparse,json,math
from pathlib import Path
import torch

from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_phase37_audit import counts

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    samples=[];totals={}
    for r in rows:
        bank=[dict(**{k:v for k,v in e.items() if k!="feature"},feature=torch.tensor(e["feature"],dtype=torch.float32)) for e in r["historical_bank"]]
        assert data_sha256(bank)==r["bank_sha256"]==r["old_training"]["capture"]["bank_sha256"]
        bytick={g["native_tick"]:g for g in r["old_training"]["gate"]["rows"]}
        chrono=r["old_training"]["chronology"]
        for e in bank:
            g=bytick[e["tick_ids"][-1]]
            assert e["target"]==g["target"] and e["feature_sha256"]==data_sha256(torch.tensor(g["actual_read"],dtype=torch.float32))
            assert e["logits_sha256"]==g["raw_logits_sha256"] and g["actual_projector_write"]
        baseline=r["arms"]["observe"];sample={}
        for mode,a in r["arms"].items():
            assert a["completed"] and a["trace"]==baseline["trace"] and a["start_W"]==baseline["start_W"]
            assert [v["selection"] for v in a["swr"]]==[v["selection"] for v in baseline["swr"]]
            assert a["bindings"]==baseline["bindings"]
            binding={b["payload_sha256"]:b for b in a["bindings"]}
            assert {i for b in binding.values() for i in b["event_indices"]}==set(range(len(bank)))
            for b in binding.values():
                actual=next(p for p in chrono if p["chronology"]==dict(b["chronology"]))
                for i in b["event_indices"]:
                    e=bank[i];g=bytick[e["tick_ids"][-1]]
                    assert g["pair_index"]==actual["pair_index"] and actual["chronology"]["tick"]<e["tick_ids"][0]<=e["tick_ids"][-1]<=actual["terminal_tick"]
            expected=[(bout["physical_tick"],i) for bout in a["swr"] for selection in bout["selection"] for i in selection["indices"]]
            assert expected==[(v["tick"],v["episode_index"]) for v in a["callback_rows"]]
            W=torch.tensor(a["start_W"],dtype=torch.float32);used=set();writes=0
            for v in a["callback_rows"]:
                if "event_index" not in v:assert not v["write"];continue
                i=v["event_index"];assert i not in used
                if mode=="sham":
                    assert r["sham_plan"][len(used)]==[v["payload_sha256"],i]
                used.add(i);e=bank[i];b=binding[v["payload_sha256"]]
                assert v["source_bound"] and v["linked"]==(i in b["event_indices"])==(mode!="sham")
                assert e["target"]==v["target"] and e["feature_sha256"]==v["feature_sha256"] and e["tick_ids"]==v["source_ticks"]
                assert v["physical_ticks"]==v["mesh_credit_event_ticks"]==0 and data_sha256(W)==v["before_W_sha256"]
                target=e["token_ids"].index(e["target"]);logits=e["feature"]@W
                loss=float(-torch.log_softmax(logits,dim=0)[target])
                assert math.isclose(loss,v["pre_loss"],rel_tol=0.,abs_tol=1e-6)
                if v["write"]:
                    assert mode!="observe" and math.isclose(loss,v["actual_loss"],rel_tol=0.,abs_tol=1e-6)
                    err=-torch.softmax(logits,dim=0);err[target]+=1.
                    prev=W.clone();W.add_(torch.outer(e["feature"],err),alpha=.1)
                    assert math.isclose(float((W-prev).norm()),v["actual_applied_norm"],abs_tol=1e-7,rel_tol=0.)
                    writes+=1
                else:assert mode=="observe"
                assert data_sha256(W)==v["after_W_sha256"]
            assert data_sha256(W)==a["end_sleep_W_sha256"]
            assert writes==(0 if mode=="observe" else len(r["sham_plan"]))
            new=a["new_training"];pilot=r["new_pilot"]
            assert new["physical_ticks"]==pilot["physical_ticks"]
            assert [x["frame_tick_ids"] for x in new["physical_receipts"]]==[x["frame_tick_ids"] for x in pilot["physical_receipts"]]
            sample[mode]=dict(sleep_ticks=a["actual_sleep_ticks"],callbacks=len(a["callback_rows"]),writes=writes,
                after_sleep=counts(a["sleep_eval"]),after_new=counts(a["evaluation"]))
            for stage in ("after_sleep","after_new"):
                for k,stats in sample[mode][stage].items():
                    dest=totals.setdefault(mode,{}).setdefault(stage,{}).setdefault(k,{})
                    for label,value in stats.items():dest[label]=dest.get(label,0)+value
        samples.append(dict(seed=r["seed"],actual_old_events=len(bank),arms=sample))
    return dict(status="AUDITED_NATIVE_EXACT_PHYSIOLOGICAL_SLEEP_SOURCE_READOUT",source_sha256=rows[0]["source_sha256"],
        samples=samples,totals=totals,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
