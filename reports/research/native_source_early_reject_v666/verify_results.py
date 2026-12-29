"""Recompute V666 actual captured prefixes, full reference parity and sham admission."""
import importlib.util
import json
from pathlib import Path
import torch

base=Path(__file__).resolve().parent
prior=base.parent/"native_source_reorder_canary_v665"
spec=importlib.util.spec_from_file_location("v665_verify",prior/"verify_results.py")
v665=importlib.util.module_from_spec(spec);spec.loader.exec_module(v665)
from tools.probes.deep_research.native_source_state_admission import eventful_keys
from tools.probes.deep_research.native_source_stream_receipt_contract import ReceiptQualifiedSourceStream
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features


def verify(path,*,expected_candidate_mode="unknown_two"):
    d=json.loads(path.read_text())
    out=v665.verify(path,expected_candidate_mode=expected_candidate_mode)
    if not d["early_stop_experiment"] or set(d["early_capture"])!={"early_sham","early_original","early_weakest"}:
        raise ValueError("unqualified native early-stop inventory")
    t=lambda v:torch.tensor(v,dtype=torch.float64)
    pre=d["capture"]["pre"]
    pre_receipts={r["key"]:r for r in pre["receipts"]}
    pre_gaps={tuple(k):(c,r) for k,c,r in zip(pre["keys"],pre["content"],pre["role"],strict=True)}
    refs={"early_sham":pre,"early_original":d["capture"]["original"],"early_weakest":d["capture"]["weakest"]}
    results={}
    for name,m in d["early_capture"].items():
        full=refs[name]
        expected_order=d["priority_order"] if name!="early_original" else full["order"]
        if m["order"]!=expected_order or m["pins"]!=full["pins"] or not m["pin_before_after_each"] or not m["exact_candidate_restored"]:
            raise ValueError("early source candidate pin/order drift")
        if not m["raw_receipts_equal"] or not m["gaps_equal"]:
            raise ValueError("early raw report parity failure")
        mkeys=eventful_keys(m["receipts"]);fkeys=eventful_keys(full["receipts"])
        if mkeys!=tuple(map(tuple,m["keys"])) or fkeys!=tuple(map(tuple,full["keys"])):
            raise ValueError("early source gap/receipt key mismatch")
        if not mkeys or not m["archive"]:
            raise ValueError("canary requires actual eventful prefix")
        f=full["archive"];a=m["archive"]
        X,Y=load_teacher_features(path.parent/a["file"],a,m["receipts"],expected_anchor_sha256=m["pins"]["weights"]["projector"],expected_archive_sha256=a["sha256"])
        Z,T=load_teacher_features(path.parent/f["file"],f,full["receipts"],expected_anchor_sha256=full["pins"]["weights"]["projector"],expected_archive_sha256=f["sha256"])
        baseline={k:(Z[i],T[i]) for i,k in enumerate(fkeys)}
        if not all(k in baseline and torch.equal(X[i],baseline[k][0]) and Y[i]==baseline[k][1] for i,k in enumerate(mkeys)):
            raise ValueError("early feature archive mismatch")
        if tuple(r["key"] for r in m["receipts"])!=tuple(expected_order[:len(m["receipts"])]):
            raise ValueError("non-prefix source execution")
        full_receipts={r["key"]:r for r in full["receipts"]}
        full_gaps={tuple(k):(c,r) for k,c,r in zip(full["keys"],full["content"],full["role"],strict=True)}
        if not all(r==full_receipts[r["key"]] for r in m["receipts"]) or not all((c,r)==full_gaps[k] for k,c,r in zip(mkeys,m["content"],m["role"],strict=True)):
            raise ValueError("raw source receipts/gaps not exact")
        ordered_pre=[pre_receipts[k] for k in expected_order];pk=eventful_keys(ordered_pre)
        gate=ReceiptQualifiedSourceStream(ordered_pre,pk,t([pre_gaps[k][0] for k in pk]),t([pre_gaps[k][1] for k in pk]),eos_token=50256)
        actual_gaps={k:(c,r) for k,c,r in zip(mkeys,m["content"],m["role"],strict=True)}
        for i,r in enumerate(m["receipts"]):
            ks=eventful_keys([r])
            z=gate.observe(r,ks,t([actual_gaps[k][0] for k in ks]),t([actual_gaps[k][1] for k in ks]))
            if z["status"]=="rejected" and i!=len(m["receipts"])-1:raise ValueError("capture continued past reject witness")
        if json.loads(json.dumps(gate.status()))!=m["gate"] or gate.status()["admitted"]!=m["full_reference_gate_admitted"]:
            raise ValueError("early source gate recomputation mismatch")
        reference_admitted=True if name=="early_sham" else d["comparisons"][name.removeprefix("early_")]["full_gate"]["admitted"]
        if gate.status()["admitted"]!=reference_admitted:raise ValueError("early gate/full actual mismatch")
        ticks=sum(r["physical_ticks"] for r in m["receipts"])
        if ticks!=m["capture_ticks"] or ticks>full["capture_ticks"]:
            raise ValueError("early physical tick arithmetic drift")
        if reference_admitted and (not gate.status()["complete_source_inventory"] or ticks!=full["capture_ticks"]):
            raise ValueError("premature accepted prefix")
        results[name]=dict(capture_ticks=ticks,full_capture_ticks=full["capture_ticks"],physical_capture_executed=True,
                           wall_seconds=m["wall_seconds"],full_wall_seconds=full["wall_seconds"],
                           feature_raw_gap_exact=True,gate=gate.status())
    old_path=prior/path.name
    if old_path.exists() and expected_candidate_mode=="unknown_two":
        old=json.loads(old_path.read_text())
        out["V665_historical_comparison"]={}
        for k in ("fit","pre","original","weakest","reverse"):
            x,y=d["capture"][k],old["capture"][k]
            # Cross-run whole-owner and prefill digest can differ; retain the
            # strict flags and require all other raw fields/feature data exact.
            # This does NOT normalize any within-run prefix/full comparison.
            exact_receipts=x["receipts"]==y["receipts"]
            xrows=[{a:v for a,v in r.items() if a!="prefill_sha256"} for r in x["receipts"]]
            yrows=[{a:v for a,v in r.items() if a!="prefill_sha256"} for r in y["receipts"]]
            row=dict(whole_owner_exact=x["pins"]["owner"]==y["pins"]["owner"],
                     all_raw_receipts_exact=exact_receipts,other_raw_fields_exact=xrows==yrows,
                     weights_exact=x["pins"]["weights"]==y["pins"]["weights"],
                     source_memory_exact=x["pins"]["source"]==y["pins"]["source"],
                     feature_labels_exact=all(x["archive"][a]==y["archive"][a] for a in ("feature_matrix_sha256","labels_sha256")),
                     full_gaps_exact=x["keys"]==y["keys"] and x["content"]==y["content"] and x["role"]==y["role"])
            out["V665_historical_comparison"][k]=row
            if not all(row[a] for a in ("other_raw_fields_exact","weights_exact","source_memory_exact","feature_labels_exact","full_gaps_exact")):
                raise ValueError("historical V665 substantive reproduction drift")
        out["V665_historical_pair_receipts_exact"]=d["pair_receipts"]==old["pair_receipts"]
        out["V665_historical_source_observation_receipts_exact"]=d["source_observations"]==old["source_observations"]
        if not out["V665_historical_pair_receipts_exact"]:
            raise ValueError("historical V665 candidate replay drift")
    out.update(native_early_stop_executed=True,early_capture=results)
    return out
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2))
