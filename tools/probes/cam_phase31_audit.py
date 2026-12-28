"""Audit actual self-contained framed checkpoint size and native restore parity."""
import argparse,json
from pathlib import Path


def audit(rows):
    assert len({(r["seed"],r["count"]) for r in rows})==len(rows)
    assert len({r["source_sha256"] for r in rows})==1
    totals={k:0 for k in ("records","native_file_bytes","packed_file_bytes","frame_bytes","rejected_attempts",
                          "actual_physical_ticks","actual_graph_reads","actual_isolated_swr_calls",
                          "actual_apical_updates","actual_accepted_transitions")}
    groups={}
    timings=[]
    for r in rows:
        dense,packed=r["ordinary"],r["framed"]
        assert dense["normalized_runtime_sha256"]==packed["normalized_runtime_sha256"]
        assert dense["native"]==packed["native"]
        assert dense["validation"]==packed["validation"] and r["native_validation"]==r["packed_validation"]
        assert dense["validation"]["valid"] and not dense["validation"]["checkpoint_mmap_used"]
        assert {x["label"] for x in r["rejected"]}=={"no_optin","missing_sha","wrong_sha","mmap","logical_tampering"}
        assert len(dense["native"]["physical"])==48 and len(dense["native"]["graph"])==r["count"]
        assert dense["native"]["swr"]["swr_gate_open"]
        assert r["native_file_bytes"]>r["packed_file_bytes"]
        totals["records"]+=r["count"];totals["native_file_bytes"]+=r["native_file_bytes"];totals["packed_file_bytes"]+=r["packed_file_bytes"]
        totals["frame_bytes"]+=r["frame_bytes"];totals["rejected_attempts"]+=len(r["rejected"])
        totals["actual_physical_ticks"]+=2*len(dense["native"]["physical"]);totals["actual_graph_reads"]+=2*len(dense["native"]["graph"])
        totals["actual_isolated_swr_calls"]+=2;totals["actual_apical_updates"]+=2*dense["native"]["apical_stats"]["apical_replay_updates"]
        totals["actual_accepted_transitions"]+=2*dense["native"]["transitions"]["accepted"]
        g=groups.setdefault(str(r["count"]),dict(fixtures=0,native_file_bytes=0,packed_file_bytes=0,frame_bytes=0))
        g["fixtures"]+=1
        for k in ("native_file_bytes","packed_file_bytes","frame_bytes"):g[k]+=r[k]
        timings.append(dict(seed=r["seed"],count=r["count"],native_save_seconds=r["native_save_seconds"],
            packed_save_seconds=r["packed_save_seconds"],native_load_seconds=dense["load_seconds"],packed_load_seconds=packed["load_seconds"]))
    for g in groups.values():g["whole_file_saving"]=1-g["packed_file_bytes"]/g["native_file_bytes"]
    return dict(status="AUDITED_NATIVE_FRAME_CHECKPOINT",source_sha256=rows[0]["source_sha256"],fixtures=len(rows),
                totals=totals,whole_file_saving=1-totals["packed_file_bytes"]/totals["native_file_bytes"],by_count=groups,
                timings=timings,G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();result=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!="timings"},indent=2))
if __name__=="__main__":main()
