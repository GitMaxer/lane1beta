"""Audit actual tagged replay budget admission and matched native physiology."""
import argparse,gzip,json,math,statistics
from pathlib import Path
from tools.probes.cam_phase23_audit import audit as energy_audit


def project(a):
    return [dict(case_id=r["case_id"],observed_output=r["observed_output"],finish_reason=r["finish_reason"],
                 content_exact=r["content_exact"],completed_correct=r["completed_correct"],
                 first_nll=r["canonical_reference"]["positions"][0]["nll"]) for r in a["rows"]] if a else None


def audit(rows,parent):
    groups={};total=0
    before={r["seed"]:r for r in parent}
    for energy in ("normal","low"):
        group=[r for r in rows if r["energy"]==energy]
        assert len({r["seed"] for r in group})==len(group)==3
        result=energy_audit(group);total+=result["physical_ticks"]
        for name,stats in result["arms"].items():
            stats.update(tagged_actual=0,matching_synapses=0,transfer_l1=0.,
                         min_admitted_forecast=None,denied_forecast=0,matched_default_physical=0,
                         matched_default_output=0)
            for r in group:
                a=r["arms"][name];trace={x[0]:x for x in a["trace"]}
                actual=sum(x[8] for x in a["trace"])
                assert a["queue_after"]==a["initial"]["queue"]-actual
                receipt=a["tagged_scope"]
                stats["tagged_actual"]+=actual;stats["matching_synapses"]+=a["actual_matching_synapses"]
                reports=[b["cortical_tagged_replay"] for b in a["bout_reports"]]
                assert sum(x["events"] for x in reports)==actual
                assert sum(x["matching_synapses"] for x in reports)==a["actual_matching_synapses"]
                stats["transfer_l1"]+=sum(x["applied_transfer_l1"] for x in reports)
                if name=="native_gate":
                    assert not receipt
                    if energy=="normal":
                        p=before[r["seed"]]["arms"]["phase_chrono"]
                        assert a["trace"]==p["trace"]
                        stats["matched_default_physical"]+=1
                        assert project(a["wake_retention"])==project(p["wake_retention"])
                        stats["matched_default_output"]+=1
                else:
                    assert actual<=8
                    assert sum(x["actual_replay"] for x in receipt)==actual
                    assert sum(x["actual_matching_synapses"] for x in receipt)==a["actual_matching_synapses"]
                    last=0
                    for q in receipt:
                        assert q["count_before"]==last
                        assert q["tick"] in trace and trace[q["tick"]][8]==q["actual_replay"]
                        assert q["count_after"]==last+int(q["actual_replay"])
                        assert q["queue_after"]==q["queue_before"]-int(q["actual_replay"])
                        last=q["count_after"]
                        if name=="forecast":
                            expected=q["count_before"]<8 and min(q["atp"])>=q["threshold"] and min(q["forecast"])>=q["threshold"]
                            assert q["admitted"]==expected
                            stats["denied_forecast"]+=int(q["count_before"]<8 and not expected)
                        if q["actual_replay"]:
                            assert q["admitted"]
                            f=min(q["forecast"])
                            stats["min_admitted_forecast"]=f if stats["min_admitted_forecast"] is None else min(f,stats["min_admitted_forecast"])
        groups[energy]=result
    return dict(status="AUDITED_NATIVE_TAGGED_BUDGET",physical_ticks=total,groups=groups,
                runtime_source_sha256=rows[0]["source_sha256"],release_permitted=False,G3_tested=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--inputs",nargs="+",type=Path,required=True);p.add_argument("--parent",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--merged",type=Path,required=True)
    a=p.parse_args();rows=[]
    for f in a.inputs:
        with gzip.open(f,"rt") as s:rows.extend(json.load(s)["fixtures"])
    with gzip.open(a.parent,"rt") as s:parent=json.load(s)["fixtures"]
    assert len({r["source_sha256"] for r in rows})==1
    result=audit(rows,parent)
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    with a.merged.open("xb") as f:
        with gzip.GzipFile(fileobj=f,mode="wb",filename="",mtime=0) as g:
            g.write(json.dumps(dict(status="NATIVE_TAGGED_REPLAY_BUDGET_NOT_ACCEPTED",fixtures=rows,
                G3_tested=False,release_permitted=False),separators=(",",":"),allow_nan=False).encode())
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
