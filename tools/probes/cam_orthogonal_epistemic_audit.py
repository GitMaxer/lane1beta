"""Independent native scope/state/receipt checks for orthogonal carrier."""
import argparse,gzip,hashlib,json,math
import numpy as np
from pathlib import Path
from tools.probes.cam_native_retry_phase_audit import audit as audit_native
from tools.probes.cam_sparse_terminal_native_audit import audit_sparse_owner
ARMS=("none_fixed","learned_phase_aligned","eligible_phase_aligned")

def audit_cue(c,mode):
    assert c["mode"]==mode and c["gain"]==1.
    if mode=="epistemic_simplex":
        assert "split_status" not in c;return
    if mode in ("epistemic_split_source","epistemic_simplex_source"):
        status=c["source_residual_status"]
        if c["position"]!=0 or not c["supported"]:assert status=="absent_or_later"
        else:
            allowed=("applied","degenerate","reverted_split_fallback") if mode=="epistemic_split_source" else ("applied","degenerate","reverted_tangent_fallback")
            assert status in allowed
            if status=="reverted_split_fallback":assert c["split_status"]!="split" and c["before"]==c["after"]
            if status=="reverted_tangent_fallback":assert c["tangent_status"]=="native_fallback" and c["before"]==c["after"]
            if status=="applied":
                assert 0<c["source_residual_norm"]<=1+1e-6 and c["source_residual_gain"]==.5
                assert c["source_alignment_after"]>=c["source_alignment_before"]-1e-6
    if mode=="epistemic_simplex_source":
        assert "split_status" not in c
        status=c["tangent_status"]
        if c["position"]!=0:assert status=="later_position_native" and c["before"]==c["after"] and c["displacement"]==0.
        else:
            assert status in ("tangent","native_fallback")
            if status=="native_fallback":assert c["before"]==c["after"] and c["displacement"]==0.
            if c["source_residual_status"]=="applied":assert status=="tangent"
        return
    if c["position"]!=0:
        assert c["split_status"]=="later_position_native" and c["before"]==c["after"] and c["displacement"]==0.;return
    if c["split_status"]!="split":
        assert c["split_status"] in ("zero_mesh","degenerate_basis","degenerate_content","unstable_geometry")
        assert c["before"]==c["after"] and c["displacement"]==0.;return
    assert 0<c["split_content_retention"]<=1+1e-6
    assert abs(c["split_content_state_cosine"])<1e-5 and c["split_basis_orthogonality_error"]<1e-5
    assert abs(c["split_state_projection_norm"]-1/math.sqrt(2.))<1e-5
    assert abs(c["split_expected_projection_norm"]-1/math.sqrt(2.))<1e-12
    assert abs(c["split_state_alignment"]-1)<1e-5

def observed_geometry(fit):
    grouped={};rows=[]
    for r in fit:
        cue=r["cues"][0];o=r["observed"][0]
        if not o["eventful"]:continue
        state=cue["state"];coarse="support" if state=="supported" else "retry" if state in ("pending","searched_miss") else "invalid"
        x=np.asarray(o["feature"],np.float64);n=np.linalg.norm(x)
        assert np.isfinite(n) and n>0
        rows.append((coarse,x/n));grouped[coarse]=grouped.get(coarse,0)+1
    within=[];between=[]
    for i,(a,x) in enumerate(rows):
        for b,y in rows[i+1:]:
            (within if a==b else between).append(float(x@y))
    return dict(observed_eventful=len(rows),class_counts=grouped,within_pairs=len(within),between_pairs=len(between),
                within_cosine=float(np.mean(within)) if within else None,between_cosine=float(np.mean(between)) if between else None,
                class_gap=float(np.mean(within)-np.mean(between)) if within and between else None)

def audit(raw,modes=("epistemic_simplex","epistemic_split","epistemic_split_permuted","epistemic_split_source")):
    if modes not in (("epistemic_simplex","epistemic_split","epistemic_split_permuted","epistemic_split_source"),("epistemic_simplex","epistemic_split_source"),("epistemic_simplex","epistemic_simplex_source","epistemic_split","epistemic_split_source")):
        raise ValueError("Exact preregistered comparative mode set")
    results=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["record_count"]==24 and set(f["train_keys"]).isdisjoint(f["held_keys"])
        assert set(f["arms"])==set(modes)
        base=f["arms"]["epistemic_simplex"];summaries={};carrier={}
        for mode,arm in f["arms"].items():
            cues=[c for r in arm["fit"] for c in r["cues"]]
            for r in arm["rows"]:
                for a in r["arms"].values():
                    for stage in (a["first"],a["second"]):
                        if stage is not None:cues.extend(stage["cues"])
            for c in cues:audit_cue(c,mode)
            split=[c for c in cues if c.get("split_status")=="split"]
            carrier[mode]=dict(cues=len(cues),split=len(split),source_residual_applied=sum(c.get("source_residual_status")=="applied" for c in cues),fallback=sum(c.get("split_status") in ("zero_mesh","degenerate_basis","degenerate_content","unstable_geometry") for c in cues),
                min_content_retention=min((c["split_content_retention"] for c in split),default=None),
                max_basis_error=max((c["split_basis_orthogonality_error"] for c in split),default=None),train_feature_geometry=observed_geometry(arm["fit"]))
            one={k:f[k] for k in ("seed","geometry","record_count","train_keys","held_keys","source_sha256","start_projector","eos_id","halt_id","retry_id","initial_restored")}
            one.update(arm);summaries[mode]=audit_native({"fixtures":[one]},arm_names=ARMS,certificate_auditor=audit_sparse_owner)[0]
            for a,b in zip(base["rows"],arm["rows"],strict=True):
                assert (a["key"],a["world"],a["expected"],a["target"])==(b["key"],b["world"],b["expected"],b["target"])
                x=a["arms"]["none_fixed"]["first"];y=b["arms"]["none_fixed"]["first"]
                assert x["warm"]==y["warm"] and x["decision"]==y["decision"]
                for k in ("state","scope_status","elapsed_hippo_ticks","blocked_hippo_ticks","gate_attempts","actual_direct_calls_at_cue","actual_inspected_at_cue","source_ids","episodic_norm","supported","before"):
                    assert x["cues"][0][k]==y["cues"][0][k]
        results.append(dict(seed=f["seed"],arms=summaries,carrier=carrier))
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_ORTHOGONAL_EPISTEMIC_CARRIER_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["carrier"],[(k,None if a["certificate"] is None else a["certificate"]["status"],[(m,s["known_supported_exact"],s["invalid_halt"],s["actual_retry"],s["missed_action"]) for m,s in a["arms"].items()]) for k,a in r["arms"].items()])
if __name__=="__main__":main()
