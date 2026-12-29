"""Recompute source-only admission and independent actual native free behavior."""
import importlib.util
import json
from pathlib import Path
import sys
import torch

base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parents[2]))
from tools.probes.native_role_crossover_v635 import inventory
from tools.probes.native_source_reorder_canary_v665 import behavior_cases
from tools.probes.deep_research.native_source_state_admission import eventful_keys,source_state_admission
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_selective_behavior_audit import summarize_behavior

def load(name,dir):
    spec=importlib.util.spec_from_file_location(name,base.parent/dir/"verify_results.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
v660=load("v660","native_polarity_cue_canary_v660")
v666=base.parent/"native_source_early_reject_v666"

def verify(path):
    d=json.loads(path.read_text())
    if not (d["status"]=="complete" and d["behavior_canary"] and d["fresh_source"] and not d["early_stop_experiment"] and d["fitted_owner_restored"] and d["priority_pre_only"] and not d["heldout_used"] and not d["release_permitted"]):
        raise ValueError("unqualified behavior canary")
    if len(d["source_observations"])!=6 or len(d["pair_receipts"])!=2 or len(d["U_lessons"])!=2 or d["actual_updates"]<=0:
        raise ValueError("native source/lesson inventory drift")
    train=tuple((f"{f.key[0]}-0",f) for f in inventory()[0]);cases=behavior_cases(train)
    expected={k:f.digest() for k,f in train}
    if {r["key"]:r["source_record_sha256"] for r in d["source_inventory"]}!=expected:
        raise ValueError("source inventory mismatch")
    old=json.loads((v666/path.name).read_text())
    if old["status"]!="complete" or not old["fresh_source"]:raise ValueError("unqualified historical comparison")
    result=dict(seed=d["seed"],status=d["status"],fitted_owner_restored=d["fitted_owner_restored"],historical={})
    t=lambda v:torch.tensor(v,dtype=torch.float64)
    keys={}
    for name in ("fit","pre","original"):
        m=d["capture"][name];q=old["capture"][name]
        a=m["archive"]
        X,Y=load_teacher_features(path.parent/a["file"],a,m["receipts"],expected_anchor_sha256=m["pins"]["weights"]["projector"],expected_archive_sha256=a["sha256"])
        keys[name]=eventful_keys(m["receipts"])
        if tuple(k[2] for k in keys[name])!=Y or keys[name]!=tuple(map(tuple,m["keys"])) or not m["pin_before_after_each"]:
            raise ValueError("source eventful archive mismatch")
        if any(r["source_record_sha256"]!=expected[r["key"]] for r in m["receipts"]):
            raise ValueError("source receipt identity drift")
        exact=dict(whole_owner=m["pins"]["owner"]==q["pins"]["owner"],whole_raw=m["receipts"]==q["receipts"],
                   weights=m["pins"]["weights"]==q["pins"]["weights"],source=m["pins"]["source"]==q["pins"]["source"],
                   features_labels=all(a[k]==q["archive"][k] for k in ("feature_matrix_sha256","labels_sha256")),
                   gaps=all(m[k]==q[k] for k in ("keys","content","role")),
                   other_raw_fields=[{k:v for k,v in r.items() if k!="prefill_sha256"} for r in m["receipts"]]==[{k:v for k,v in r.items() if k!="prefill_sha256"} for r in q["receipts"]])
        if not all(exact[k] for k in ("weights","source","features_labels","gaps","other_raw_fields")):
            raise ValueError("fresh V666 substantive source reproduction failed")
        result["historical"][name]=exact
    if d["pair_receipts"]!=old["pair_receipts"]:raise ValueError("V666 actual lesson receipt drift")
    pre=d["capture"]["pre"];candidate=d["capture"]["original"]
    gate=source_state_admission(keys["pre"],t(pre["content"]),t(pre["role"]),keys["original"],t(candidate["content"]),t(candidate["role"]),eos_token=50256)
    if json.loads(json.dumps(gate))!=d["comparisons"]["original"]["full_gate"] or gate["admitted"]!=old["comparisons"]["original"]["full_gate"]["admitted"]:
        raise ValueError("source gate reproduction mismatch")
    result["source_gate"]=dict(admitted=gate["admitted"],protected=gate["protected"],lost=gate["lost"])
    result["actual_updates"]=d["actual_updates"];result["candidate_replay_ticks"]=d["candidate_replay_ticks"]
    out={}
    for name,reference in (("pre",pre),("candidate",candidate)):
        m=d["behavior"][name]
        if m["pins"]!=reference["pins"] or not m["exact_owner_restored"] or m["heldout_used_for_choice"]:
            raise ValueError("behavior evaluation owner/selection drift")
        out[name]={}
        for group,c in cases.items():
            r=m["reports"][group]
            v660.exact_case_inventory(r,c)
            out[name][group]=dict(correct=r["completed_correct"],cases=r["case_count"],physical_ticks=r["physical_ticks"],
                                  behavior=summarize_behavior(r),outputs={x["case_id"]:x["observed_output"] for x in r["rows"]})
    result["behavior"]=out
    result["paired"]={}
    for group in cases:
        a=d["behavior"]["pre"]["reports"][group]["rows"];b=d["behavior"]["candidate"]["reports"][group]["rows"]
        result["paired"][group]=dict(retained=sum(x["completed_correct"] and y["completed_correct"] for x,y in zip(a,b,strict=True)),
                    lost=sum(x["completed_correct"] and not y["completed_correct"] for x,y in zip(a,b,strict=True)),
                    acquired=sum(not x["completed_correct"] and y["completed_correct"] for x,y in zip(a,b,strict=True)),
                    same_raw=sum(x==y for x,y in zip(a,b,strict=True)))
    return result
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2))
