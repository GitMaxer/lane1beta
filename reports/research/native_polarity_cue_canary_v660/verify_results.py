"""Audit guarded input-role polarity fixed-W canary and unknown-live controls."""
import collections,importlib.util,json
from pathlib import Path
base=Path(__file__).resolve().parent
def load(name,dir):
    spec=importlib.util.spec_from_file_location(name,base.parent/dir/"verify_results.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
v652=load("v652","native_coordination_cue_canary_v652");v631=v652.v631;v639=v652.v639;v648=v652.v648
def exact_case_inventory(report,cases):
    """Recompute C/P scoring from preregistered case text and raw decision ledger."""
    from dataclasses import asdict
    from ziwago.organism.trainer_handoff import data_sha256
    if report["cases_sha256"]!=data_sha256([asdict(x) for x in cases]) or report["case_count"]!=len(cases):
        raise ValueError("canary declared inventory drift")
    if len(report["rows"])!=len(cases) or not report["observed_rollout_receipts_verified"] or report["release_permitted"]:
        raise ValueError("unqualified canary report")
    for row,case in zip(report["rows"],cases,strict=True):
        if (row["case_id"],row["family_id"])!=(case.case_id,case.family_id) or not row["native_surface_verified"]:
            raise ValueError("canary row identity/receipt drift")
        raw=row["raw_decisions"];decisions=[];eventless=0
        if not raw or len(raw)>8 or row["decision_count"]!=len(raw):
            raise ValueError("canary raw decision inventory")
        for r in raw:
            if type(r["eventful"]) is not bool or r["raw_eos"]["available"] is not r["eventful"]:
                raise ValueError("canary physical event ledger drift")
            eventless+=not r["eventful"]
            if r["eventful"] and (r["vocabulary"]!=50257 or r["raw_eos"]["winner_token_id"]!=r["argmax"]):
                raise ValueError("canary full vocabulary evidence drift")
            if r["selected"] is not None:
                if not r["eventful"] or type(r["selected"]) is not int or r["selected"]!=r["argmax"]:
                    raise ValueError("canary raw winner mismatch")
                decisions.append(r["selected"])
        eos=bool(decisions and decisions[-1]==50256)
        exact=bool(row["observed_output"].strip()) and row["observed_output"].strip() in {v.strip() for v in case.accepted}
        if (decisions!=row["decision_ids"] or [t for t in decisions if t!=50256]!=row["surface_ids"] or 50256 in decisions[:-1] or
            eos!=(row["finish_reason"]=="learned_eos") or eos!=row["learned_eos"] or eventless!=row["eventless_decisions"] or
            exact!=row["content_exact"] or (exact and eos and not eventless)!=row["completed_correct"]):
            raise ValueError("canary raw completion/declared answer drift")
        ticks=sum(row[k] for k in ("observed_distribution_ticks","observed_prefill_ticks","observed_post_distribution_ticks","observed_between_distribution_ticks"))
        if ticks!=row["physical_ticks"] or ticks<=0:
            raise ValueError("canary physical tick receipt drift")
    if sum(r["completed_correct"] for r in report["rows"])!=report["completed_correct"]:
        raise ValueError("canary aggregate mismatch")
    return True

def verify(path):
    d=json.loads(path.read_text());out=v631.verify(path)
    if d["status"].startswith("held_A_gate"):return out
    r=d["coupled_arms"]["slab_1"];p=r["B4_retention_protocol"];m=r["mixed_scope"];c=m["polarity_crossover"]
    if not p["polarity_canary_test"] or p["canary_budget"]!=8 or p["heldout_used_for_choice"] or not p["source_only"]:
        raise ValueError("unqualified polarity canary")
    calibration=d["polarity_calibration"]
    if any(calibration[k] for k in ("answer_used","B_filler_used","heldout_used")):
        raise ValueError("polarity fit leakage")
    for t in ("B4_source_trace","B4_scope_source_trace"):v631.trace(r[t],path,p["B4_W_sha"])
    z=v631.stage(m,r["blend"],d["vocab_count"])
    if not m["B4_anchor_restored"] or max(m["B4_source_floor"].values())>2e-6 or max(m["B4_scope_floor"].values())>2e-6:
        raise ValueError("source floor/restore breach")
    if not(c["exact_owner_restored"] and c["off_raw_parity"]) or c["weights"]["projector"]!=m["final_W_sha256"] or c["source"]!=p["source"] or c["baseline_variant"]!="evidence_coordination" or c["intervention_variant"]!="evidence_polarity":
        raise ValueError("fixed W source rollback breach")
    out["mixed_stage"]=z
    out["polarity"]={}
    for label in ("off","on","off_repeat"):
        rows=c[label]
        out["polarity"][label]=dict(aggregate=v631.outcome(rows),U=v648.cohort(rows["U"]["rows"]),
              B=v639.summarize(rows["B"]["rows"],d["scope_bag_audit"]),C=v652.groups(rows["C"]["rows"]),P=v652.groups(rows["P"]["rows"]),
              counts={g:v["role_resolution_counts"] for g,v in rows.items()})
    for g,v in c["off"].items():
        if v["rows"]!=c["off_repeat"][g]["rows"] or [x["case_id"] for x in v["rows"]]!=[x["case_id"] for x in c["on"][g]["rows"]]:
            raise ValueError("fixed-W polarity inventory/parity failure")
    if set(c["off"])!={"A","B","U","C","P"} or set(c["on"])!=set(c["off"]) or set(c["off_repeat"])!=set(c["off"]):
        raise ValueError("crossover group inventory drift")
    from tools.probes.native_polarity_cue_canary_v660 import canary,polarity_reserve
    out["declared_inventory_and_raw_scoring"]={label:all((exact_case_inventory(c[label]["C"],canary()),exact_case_inventory(c[label]["P"],polarity_reserve()))) for label in ("off","on","off_repeat")}
    out["unaffected_raw_parity"]={g:c["off"][g]["rows"]==c["on"][g]["rows"] for g in ("A","B","U")}
    for g,exception in (("C","exclude_first_live"),("P","first_unknown")):
        old=[x for x in c["off"][g]["rows"] if x["family_id"]!=exception]
        new=[x for x in c["on"][g]["rows"] if x["family_id"]!=exception]
        out["unaffected_raw_parity"][g]=old==new
    if not all(out["unaffected_raw_parity"].values()):
        raise ValueError("protected canary raw parity failure")
    prior=json.loads((base.parent/"native_coordination_cue_canary_v652"/path.name).read_text())["coupled_arms"]["slab_1"]
    out["V652_parity"]={}
    def equal_report(a,b):
        for g in b:
            x=a[g];y=b[g]
            if {k:v for k,v in x.items() if k!="role_resolution_counts"}!={k:v for k,v in y.items() if k!="role_resolution_counts"}:return False
            if {k:v for k,v in x["role_resolution_counts"].items() if v}!={k:v for k,v in y["role_resolution_counts"].items() if v}:return False
        return True
    for stage in ("B4","mixed_scope"):
        x=r[stage];y=prior[stage]
        out["V652_parity"][stage]=dict(W=x["final_W_sha256"]==y["final_W_sha256"],original=equal_report(x["result"],y["result"]),
            scoped=equal_report(x["role_crossover"]["guarded"],y["role_crossover"]["guarded"]),native_credit=x["local_receipts"]==y["local_receipts"],replay=x["replay"]==y["replay"])
        if stage=="mixed_scope":out["V652_parity"][stage]["coordination_baseline"]=equal_report(c["off"],y["coordination_crossover"]["on"])
    if not all(all(x.values()) for x in out["V652_parity"].values()):raise ValueError("V652 fixed-W baseline parity failure")
    controls=("plain_but","double_negative","negative_and")
    out["unsupported_polarity_raw_parity"]={k:all(a==b for a,b in zip([x for x in c["off"]["P"]["rows"] if x["family_id"]==k],[x for x in c["on"]["P"]["rows"] if x["family_id"]==k],strict=True)) for k in controls}
    ids=d["canary_input_audit"]
    out["unknown_live_same_bag_pairs"]=[dict(i=i,equal=collections.Counter(ids[f"P-first-unknown-{i}"])==collections.Counter(ids[f"P-second-unknown-{i}"])) for i in range(6)]
    if not all(out["unsupported_polarity_raw_parity"].values()) or not all(p["equal"] for p in out["unknown_live_same_bag_pairs"]):
        raise ValueError("unsupported polarity or exact-bag control failed")
    return out
if __name__=="__main__":print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
