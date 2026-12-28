"""Audit 4x256 actual max-min replication and separate access/clock controls."""
import argparse,collections,hashlib,json
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_certified_maxmin_credit_audit import audit as maxmin_audit
from tools.probes.cam_source_pair_credit_audit import summarize

def check_control(row,W,records,primary,known_end):
    allowed=set(row["decision"]["allowed_ids"])
    assert row["key"] in (2,3) and row["valid_at"]=={"A":5,"B":15,"conflict":25,"unknown":35,"future":5}[row["world"]]
    known=row["known_at"];assert known==(0 if row["world"]=="future" else known_end)
    active=[a for a in records if a["key"]==row["key"] and a["start"]<=row["valid_at"]<a["end"] and a["acquired"]<=known]
    expected={a["value"] for a in active}
    if len(expected)==1:assert row["expected"]==next(iter(expected)) and allowed=={a["episode_id"] for a in active}
    else:assert row["expected"] is None and not allowed
    assert row["prompt"]==primary["prompt"]
    mode=row["bucket_mode"];events=row["token_events"]
    assert mode in ("native","expand") and type(events) is bool
    if row["world"]=="future":assert mode=="expand" and events
    else:
        assert row["decision"]==primary["decision"]
        assert (mode,events) in (("native",True),("expand",False))
    assert [(w["tick"],w["q_sha"]) for w in row["warm"]]==[(w["tick"],w["q_sha"]) for w in primary["warm"]]
    for i,w in enumerate(row["warm"]):
        assert len(row["warm"])==4 and set(w["ids"])<=allowed
        if i:assert w["token_index"]==row["warm"][i-1]["token_index"]+int(events)
    if mode=="native":assert all(not x["added"] for x in row["expansions"])
    for q in row["receipts"]:
        if q.get("kind")=="ppr":assert set(q["seeds"]+q["ranked_ids"]+q["chain"])<=allowed
        elif q.get("kind")=="language":assert set(q["after"])<=allowed
        else:assert set(q["actual_ids"])<=allowed
    assert not row["conditional"] and len(row["observed"])==len(row["free"]["raw_decisions"])
    for o,d in zip(row["observed"],row["free"]["raw_decisions"],strict=True):
        assert set(o["sources"])<=allowed and o["q_sha"]==d["query_sha256"] and o["logits_sha256"]==d["raw_logits_sha256"] and o["eventful"]==d["eventful"]
        assert o["ticks"]==list(range(o["ticks"][0],o["ticks"][-1]+1))
        x=torch.tensor(o["feature"],dtype=torch.float32);z=torch.tensor(o["logits"],dtype=torch.float32)
        assert data_sha256(x)==o["feature_sha256"] and data_sha256(z)==o["logits_sha256"]
        if o["eventful"]:
            assert torch.allclose(x@W,z,rtol=1e-6,atol=2e-6)
            assert o["vocab"][int(z.argmax())]==o["argmax"]

def score_coverage(row,counter):
    answer=bool(row["free"]["observed_output"].strip())
    correct=row["expected"] is not None and row["free"]["completed_correct"]
    counter["cases"]+=1
    counter["nonempty"]+=answer
    counter["complete_correct"]+=bool(correct)
    counter["nonempty_without_complete_correct"]+=bool(answer and not correct)
    counter["known_nonempty"]+=bool(answer and row["expected"] is not None)

def score_unsupported(row,known_ids,counter):
    if row["expected"] is not None:return
    free=row["free"];surface=free["surface_ids"]
    counter["nonknown"]+=1
    counter["nonknown_nonempty"]+=bool(free["observed_output"].strip())
    counter["nonknown_first_is_known_value"]+=bool(surface and surface[0] in known_ids)
    counter["nonknown_empty_eos"]+=bool(free["empty"] and free["learned_eos"])
    counter["nonknown_no_mesh_event"]+=free["finish_reason"]=="no_mesh_event"

def control_metrics(f,arm,rows,name,known_ids):
    totals=collections.Counter()
    for r in rows:
        summarize(r,totals,f["eos_id"])
        score_coverage(r,totals)
        totals["no_mesh_event"]+=r["free"]["finish_reason"]=="no_mesh_event"
        totals["native_direct_calls"]+=sum("actual_ids" in q for q in r["receipts"])
        totals["inspected_records"]+=sum(q.get("actual_inspected_records",0) for q in r["receipts"])
        if r["expected"] is None:
            surface=r["free"]["surface_ids"]
            totals["nonknown_first_is_known_value"]+=bool(surface and surface[0] in known_ids[r["key"]])
            totals["nonknown_empty_eos"]+=bool(r["free"]["empty"] and r["free"]["learned_eos"])
            totals["nonknown_no_mesh_event"]+=r["free"]["finish_reason"]=="no_mesh_event"
    if name!="future":
        for key in (2,3):
            rr=[next(r for r in rows if r["key"]==key and r["world"]==w) for w in ("A","B")]
            totals["pairs"]+=1;totals["both_correct"]+=all(r["free"]["completed_correct"] for r in rr)
    return totals

def audit(raw):
    assert raw["status"]=="ACTUAL_SCALED_NATIVE_CERTIFIED_MAXMIN_CREDIT_DIAGNOSTIC" and not raw["G3_tested"] and not raw["release_permitted"]
    # Reuse prior independent validation for all primary trajectories.
    primary=maxmin_audit(dict(raw,status="ACTUAL_NATIVE_CERTIFIED_MAXMIN_CREDIT_DIAGNOSTIC"))
    all_controls=collections.defaultdict(collections.Counter);matched_controls=collections.defaultdict(collections.Counter);policy_controls=collections.defaultdict(collections.Counter)
    actual_control_ticks=0;geometry_frames=0;active_ids=set();unsupported=collections.defaultdict(collections.Counter);coverage=collections.defaultdict(collections.Counter)
    for f in raw["fixtures"]:
        assert f["geometry"]=={"columns":4,"neurons_per_column":256,"top_k":2}
        records=[{**a,**b} for a,b in zip(f["specs"],f["records"],strict=True)]
        all_actual=f["fit"]+[r for a in f["arms"].values() for name in ("evaluation","controls","future") for r in a[name]]
        for r in all_actual:
            for d in r["free"]["raw_decisions"]:
                for frame in d["delivery"]["frames"]:
                    assert frame["destination_cells"]==256 and set(frame["active_zones"])<=set(range(4))
                    geometry_frames+=1;active_ids.update(frame["active_zones"])
        for r in records:assert r["value"] not in r["query"].split() and r["query"]!=r["prompt"]
        has_write=f.get("certificate") is not None and f["certificate"]["actual_projector_atomic_writes"]==1
        for arm,a in f["arms"].items():
            if not a.get("ordinary_reference"):
                ev={(r["key"],r["world"]):r for r in a["evaluation"]}
                known_ids={j:{ev[j,"A"]["target"],ev[j,"B"]["target"]} for j in range(4)}
                for r in a["evaluation"]:
                    score_unsupported(r,known_ids[r["key"]],unsupported[f"{arm}/{'train' if r['key'] in (0,1) else 'held'}"])
                    score_coverage(r,coverage[f"{arm}/{'train' if r['key'] in (0,1) else 'held'}"])
            if arm not in ("ordinary","maxmin") or a.get("ordinary_reference"):
                assert not a["controls"] and not a["future"];continue
            assert len(a["controls"])==16 and len(a["future"])==2 and len(a["evaluation"])==16
            W=torch.tensor(a["projector"],dtype=torch.float32)
            core={(r["key"],r["world"]):r for r in a["evaluation"]}
            for r in a["controls"]+a["future"]:
                p=core[r["key"],"A" if r["world"]=="future" else r["world"]]
                check_control(r,W,records,p,f["train_ticks"])
                actual_control_ticks+=len(r["warm"])+r["free"]["physical_ticks"]
            sets={"expand_events":[r for r in a["evaluation"] if r["key"] in (2,3)],
                "native_events":[r for r in a["controls"] if r["bucket_mode"]=="native"],
                "expand_hold":[r for r in a["controls"] if not r["token_events"]],
                "future":a["future"]}
            for name,rows in sets.items():
                assert len(rows)==(2 if name=="future" else 8)
                m=control_metrics(f,arm,rows,name,known_ids)
                all_controls[f"{arm}/{name}"].update(m)
                if has_write:matched_controls[f"{arm}/{name}"].update(m)
                if arm==("maxmin" if has_write else "ordinary"):policy_controls[name].update(m)
    return dict(primary=primary,all_real_control_metrics={k:dict(v) for k,v in all_controls.items()},matched_actual_write_controls={k:dict(v) for k,v in matched_controls.items()},maxmin_policy_control_itt_metrics={k:dict(v) for k,v in policy_controls.items()},policy_control_no_write_uses_ordinary_reference=True,additional_control_physical_ticks=actual_control_ticks,actual_native_geometry_frames=geometry_frames,observed_active_zone_ids=sorted(active_ids),primary_unsupported_output_metrics={k:dict(v) for k,v in unsupported.items()},primary_answer_coverage_counts={k:dict(v) for k,v in coverage.items()})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes();data=json.loads(buf);r=dict(status="PASS",raw_sha256=hashlib.sha256(buf).hexdigest(),source_sha256=sorted({f["source_sha256"] for f in data["fixtures"]}),**audit(data))
    with a.out.open("x") as f:json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps(r,indent=2))
if __name__=="__main__":main()
