"""Independent raw receipt audit for Phase XXII (no owner mutation)."""
import argparse,json,statistics
from pathlib import Path


def audit(current,parent):
    fixtures=current["fixtures"]
    prior={r["seed"]:r for r in parent["fixtures"]}
    totals=dict(physical_ticks=0,actual_native_replayed_episodes=0,language_episodes_written=0,
                apical_updates=0,proved_transitions=0,unproved_legacy_transitions=0,
                gate_closed_trials=0,conditioned_physical_trials=0,default_parent_comparisons=0)
    by_arm={}
    for s in fixtures:
        p=prior[s["seed"]]
        for name,row in s["arms"].items():
            before,after=row["before"],row["after"]
            dt=after["tick"]-before["tick"]
            assert dt==64==after["cortex_tick"]-before["cortex_tick"]==after["time_ms"]-before["time_ms"]
            totals["physical_ticks"]+=dt
            report=row["report"]
            assert report["phase"]=="nrem" and not report["completed"] and row["sequence_exact"] is True
            gate=report["hippocampus_swr_gate"]
            assert gate["nrem_ticks"]==dt
            swr=report.get("hippocampus_sleep",{})
            ids=swr.get("replayed",[])
            stats=report["hippocampus_swr_cortical_write"]
            assert len(ids)==stats["episodes_seen"]
            totals["actual_native_replayed_episodes"]+=len(ids)
            totals["language_episodes_written"]+=stats["episodes_written"]
            totals["apical_updates"]+=stats["apical_replay_updates"]
            if name.startswith("unconditioned"):
                assert not gate["swr_attempted"] and not row["scope"] and not ids
                totals["gate_closed_trials"]+=1
            else:
                totals["conditioned_physical_trials"]+=1
                assert gate["swr_attempt_sample_source"]=="physical_tick" and gate["first_joint_gate_ms"]==5
                assert not gate["request_boundary_sample"]["swr_gates_overlap"]
                assert stats["episodes_written"]==4==len(ids)
            sign=-1 if swr.get("replay_direction")=="reverse" else 1
            rea=[]
            for a,b in zip(ids,ids[1:]):
                i,j=(a,b) if sign==1 else (b,a)
                x,y=s["residents"][i],s["residents"][j]
                if (x["source_sha256"]==y["source_sha256"] and x["trajectory_id"]==y["trajectory_id"]
                        and y["step"]==x["step"]+1 and y["previous_tick"]==x["tick"] and y["tick"]>x["tick"]):
                    rea.append([i,j])
            assert rea==row["proved_edges"]
            totals["proved_transitions"]+=len(rea)
            if name=="legacy":totals["unproved_legacy_transitions"]+=max(0,len(ids)-1)-len(rea)
            if row["scope"]:
                scope=row["scope"][0]
                assert scope["physical_tick"]==before["tick"]+5
                assert scope["bank_sha256"]==row["bank_sha256"]
                assert scope["transition_report"]["accepted"]==len(rea)
                if scope["selection"]:
                    assert scope["selection"][0]["indices"]==ids
            if name in ("legacy","unconditioned"):
                # Owner-wide hash depends on process-local snapshot details.
                # Compare every other archived field, including bank digest,
                # exact report, physical chemistry, weights deltas and scores.
                assert {k:v for k,v in row.items() if k!="anchor_sha256"}=={k:v for k,v in p["arms"][name].items() if k!="anchor_sha256"}
                totals["default_parent_comparisons"]+=1
            by_arm.setdefault(name,[]).append(row)
    summary={}
    for name,rows in by_arm.items():
        summary[name]=dict(proved_transitions=sum(len(r["proved_edges"]) for r in rows),
            actual_swr=sum(len(r["report"].get("hippocampus_sleep",{}).get("replayed",[])) for r in rows),
            actual_apical_updates=sum(r["report"]["hippocampus_swr_cortical_write"]["apical_replay_updates"] for r in rows),
            f1_before=statistics.mean(p["f1"] for r in rows for p in r["before_prediction"]),
            f1_after=statistics.mean(p["f1"] for r in rows for p in r["after_prediction"]),
            exact_after=sum(p["exact"] for r in rows for p in r["after_prediction"]),
            atp_mean_delta=statistics.mean(statistics.mean(r["after"]["atp"])-statistics.mean(r["before"]["atp"]) for r in rows))
    return dict(status="AUDITED_PHYSICAL_NREM_RECEIPTS",totals=totals,arms=summary,
                parent_source_sha256=parent["fixtures"][0]["source_sha256"],
                current_source_sha256=fixtures[0]["source_sha256"],release_permitted=False,G3_tested=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--current",type=Path,required=True);p.add_argument("--parent",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=audit(json.loads(a.current.read_text()),json.loads(a.parent.read_text()))
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
