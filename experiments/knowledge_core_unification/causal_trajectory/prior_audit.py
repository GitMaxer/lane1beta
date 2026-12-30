"""Pinned forensic evidence: distinguish source-document novelty from physics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from causal import replay_audit, need

PRIOR=Path(__file__).resolve().parents[1]/"native_trajectory"
sys.path.insert(0,str(PRIOR))
from trajectory import digest

REPORT_SHA="7743f69a412460f4e2bb76e99a00acb40be4ab0ac71fe74846cb344f9ea77ece"


def checkpoint_audit(root):
    raw=(root/"rfc21-native.json").read_bytes()
    need(hashlib.sha256(raw).hexdigest()==REPORT_SHA,"pinned RFC21 report")
    report=json.loads(raw);need(report["integrity_pass"] is True,"archive integrity")
    out={}
    for mode in ("static","position"):
        arm=report["arms"][mode];e=arm["experiments"]["wrapper"]
        cp=json.loads((root/"rfc21-checkpoints"/f"{mode}-wrapper.json").read_text())
        need(digest(cp["payload"])==cp["sha256"]==e["checkpoint_sha256"],"checkpoint digest")
        f,c=(cp["payload"][k] for k in ("fit","cal"))
        need(len(f)==len(c)==16,"expected source count")
        audit=replay_audit({"fit":[(v["document"],v["state"]) for v in f],
                            "cal":[(v["document"],v["state"]) for v in c]})
        out[mode]={"native_episodes":arm["source"]["episodes"],"native_pairs":arm["source"]["physical_pairs"],
                   "physical":audit,"checkpoint_sha256":cp["sha256"],
                   "panels":{k:{"cal_accepted":v["calibration"]["accepted"],"held_coverage":v["hold"]["coverage"]}
                             for k,v in arm["experiments"].items()},
                   "held_rmse":{k:{m:v[m] for m in ("one","roll")} for k,v in e["hold"]["metrics"].items()}}
    return {"scope":"pinned prior actual archived checkpoint FIT/CAL; HOLD vectors not in checkpoint",
            "source_report_sha256":REPORT_SHA,"arms":out,"archive_operator_eligible":False}


def raw_audit(root):
    from blue_archive import load,PINS
    out={}
    for mode in PINS:
        episodes,source=load(root,mode)
        audit=replay_audit({name:[(e.document,e.state) for e in episodes if e.template==i]
                            for i,name in enumerate(("fit","cal","hold"))})
        out[mode]={"source":source,"physical":audit,"independent_physics":audit["independent"]}
    return {"scope":"pinned raw actual Blue03J physical frames, FIT/CAL/HOLD","arms":out,
            "archive_operator_eligible":False}


def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prior-ci",type=Path);g.add_argument("--blue-root",type=Path)
    p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    r=checkpoint_audit(a.prior_ci) if a.prior_ci else raw_audit(a.blue_root)
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
    for mode,arm in r["arms"].items():
        print(mode,[(k,len(v["exact"]),len(v["near"]),v["right_count"]) for k,v in arm["physical"]["comparisons"].items()])
if __name__=="__main__":main()
