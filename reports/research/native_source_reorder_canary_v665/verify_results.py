"""Recompute V665 exact reordered physical receipts and archived source rows."""
import json,sys
from pathlib import Path
import torch

base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parents[2]))
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_source_state_admission import eventful_keys,source_state_admission
from tools.probes.deep_research.native_source_stream_receipt_contract import ReceiptQualifiedSourceStream
from tools.probes.deep_research.native_source_reject_priority import source_priority


def verify(path,*,expected_candidate_mode="unknown_two"):
    d=json.loads(path.read_text())
    if d["status"]!="complete" or d["release_permitted"] or d["heldout_used"] or not d["fitted_owner_restored"] or not d["priority_pre_only"]:
        raise ValueError("unqualified native V665 result")
    if len(d["source_observations"])!=6 or len(d["source_inventory"])!=6 or d["actual_updates"]<=0:
        raise ValueError("unqualified source/candidate inventory")
    if d.get("candidate_mode","unknown_two")!=expected_candidate_mode:
        raise ValueError("candidate lesson policy drift")
    if expected_candidate_mode=="unknown_two":
        if len(d["U_lessons"])!=2 or len(d["pair_receipts"])!=2:raise ValueError("unknown lesson inventory drift")
    elif expected_candidate_mode=="source_replay_one":
        first=d["source_inventory"][0]
        if d["U_lessons"] or len(d["pair_receipts"])!=1 or d["source_replay_lesson"]!={"key":first["key"],"source_record_sha256":first["source_record_sha256"]}:
            raise ValueError("source replay inventory drift")
    else:raise ValueError("unsupported candidate lesson policy")
    order=tuple(r["key"] for r in d["source_inventory"])
    expected={r["key"]:r["source_record_sha256"] for r in d["source_inventory"]}
    rows={}
    t=lambda v:torch.tensor(v,dtype=torch.float64)
    for name,m in d["capture"].items():
        if not m["pin_before_after_each"]:raise ValueError("missing per-prompt owner qualification")
        a=m["archive"]
        X,Y=load_teacher_features(path.parent/a["file"],a,m["receipts"],expected_anchor_sha256=m["pins"]["weights"]["projector"],expected_archive_sha256=a["sha256"])
        keys=eventful_keys(m["receipts"])
        if keys!=tuple(map(tuple,m["keys"])) or len(keys)!=m["rows"] or tuple(k[2] for k in keys)!=Y:
            raise ValueError("physical source row inventory drift")
        if tuple(r["key"] for r in m["receipts"])!=tuple(m["order"]) or set(m["order"])!=set(order) or len(m["order"])!=len(order):
            raise ValueError("physical source prompt inventory drift")
        if any(r["source_record_sha256"]!=expected[r["key"]] for r in m["receipts"]):
            raise ValueError("source record digest drift")
        if m["capture_ticks"]!=sum(r["physical_ticks"] for r in m["receipts"]):
            raise ValueError("source tick inventory drift")
        if not len(m["content"])==len(m["role"])==len(keys):raise ValueError("gap alignment drift")
        rows[name]=dict(features={k:X[i] for i,k in enumerate(keys)},gaps={k:(c,r) for k,c,r in zip(keys,m["content"],m["role"],strict=True)},
                        receipts={r["key"]:r for r in m["receipts"]},keys=keys)
    pre=d["capture"]["pre"];kpre=rows["pre"]["keys"]
    expected_priority=source_priority(order,kpre,pre["content"],pre["role"],eos=50256,policy="weakest")
    if tuple(d["priority_order"])!=expected_priority:raise ValueError("pre-only order drift")
    positive=sum(r>0 and (k[2]==50256 or c>0) for k,c,r in zip(kpre,pre["content"],pre["role"],strict=True))
    if positive!=d["pre_positive_positions"] or not positive:raise ValueError("positive pre source support drift")
    candidate=d["candidate_pins"]
    if candidate["source"]!=pre["pins"]["source"]:raise ValueError("candidate source pin drift")
    ref=rows["original"];out={}
    pre_gap=rows["pre"]["gaps"]
    for name,expected_order in (("original",order),("weakest",expected_priority),("reverse",tuple(reversed(order)))):
        m=d["capture"][name];r=rows[name]
        if tuple(m["order"])!=expected_order or m["pins"]!=candidate or not d["comparisons"][name]["candidate_pin_restored"]:
            raise ValueError("candidate owner/order pin drift")
        same_features=set(r["features"])==set(ref["features"]) and all(torch.equal(r["features"][k],ref["features"][k]) for k in ref["features"])
        exact=m["capture_ticks"]==d["capture"]["original"]["capture_ticks"] and r["receipts"]==ref["receipts"] and same_features and r["gaps"]==ref["gaps"]
        if not exact:raise ValueError("reordered physical receipt/feature/gap parity failure")
        decision=source_state_admission(kpre,t(pre["content"]),t(pre["role"]),r["keys"],t(m["content"]),t(m["role"]),eos_token=50256)
        if json.loads(json.dumps(decision))!=d["comparisons"][name]["full_gate"]:raise ValueError("candidate gate recomputation mismatch")
        if decision["admitted"]!=d["comparisons"]["original"]["full_gate"]["admitted"]:raise ValueError("full gate parity failure")
        prep=[rows["pre"]["receipts"][k] for k in expected_order];kk=eventful_keys(prep)
        g=ReceiptQualifiedSourceStream(prep,kk,t([pre_gap[k][0] for k in kk]),t([pre_gap[k][1] for k in kk]),eos_token=50256)
        ticks=0
        for key in expected_order:
            rc=r["receipts"][key];ks=eventful_keys([rc])
            z=g.observe(rc,ks,t([r["gaps"][k][0] for k in ks]),t([r["gaps"][k][1] for k in ks]))
            ticks+=rc["physical_ticks"]
            if z["status"]=="rejected":break
        if json.loads(json.dumps(g.status()))!=d["comparisons"][name]["stream_gate"] or g.status()["admitted"]!=decision["admitted"]:
            raise ValueError("stream gate parity failure")
        out[name]=dict(capture_ticks=m["capture_ticks"],eventful_rows=m["rows"],order=expected_order,
                       raw_features_gaps_ticks_exact=exact,protected=decision["protected"],lost=decision["lost"],admitted=decision["admitted"],
                       hypothetical_reject_only_capture_ticks=ticks,stream_gate=g.status())
    return dict(seed=d["seed"],status="complete",source_observations=len(d["source_observations"]),pre_positive=positive,
                candidate_replay_ticks=d["candidate_replay_ticks"],actual_updates=d["actual_updates"],
                fitted_owner_restored=d["fitted_owner_restored"],candidate_reordered_full_capture=True,native_early_stop_executed=False,
                comparisons=out)
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2))
