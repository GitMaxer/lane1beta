"""Independently recheck actual frame owner receipts and accounted storage."""
import argparse,json
from pathlib import Path


def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    assert len({(r["seed"],r["order"]) for r in rows})==len(rows)
    totals={k:0 for k in ("records","dense_tensor_bytes","dense_accounted","descriptor_accounted",
                          "frame_accounted","frame_encoded","frame_raw","archive_bytes","physical_ticks",
                          "graph_reads","actual_apical_updates","accepted_transitions","native_swr_calls",
                          "corruption_rejected","released_objects","frame_materialized_rows")}
    timings=[]
    for r in rows:
        dense=r["native_dense"];descriptor,frame,archive=r["arms"]
        assert [x["mode"] for x in r["arms"]]==["descriptor","frame","archive"]
        assert dense==descriptor["native"]==frame["native"]==archive["native"]
        d,f,a=(x["storage"] for x in r["arms"])
        assert f["exact_sha256"]==a["exact_sha256"]==d["exact_sha256"]==dense["final_bank_sha256"]
        assert f["dense_tree_accounted_bytes"]==a["dense_tree_accounted_bytes"]==d["dense_tree_accounted_bytes"]
        assert f["packed_tree_accounted_bytes"]==a["packed_tree_accounted_bytes"]<d["packed_tree_accounted_bytes"]
        assert not f["dense_tensor_objects_still_live"] and not a["dense_tensor_objects_still_live"] and not d["dense_tensor_objects_still_live"]
        assert not f["archive_loaded"] and a["archive_loaded"] and r["corruption_rejected"]
        assert dense["swr"]["swr_gate_open"] and len(dense["physical"])==48 and len(dense["graph"])==f["records"]
        assert r["archive_bytes"]==f["frame_payload_bytes"]+5+32+2+4*f["records"]+32
        assert dense["transitions"]["accepted"]==(3 if r["order"]=="contiguous" else 0)
        totals["records"]+=f["records"];totals["dense_tensor_bytes"]+=f["dense_tensor_storage_bytes"];totals["dense_accounted"]+=f["dense_tree_accounted_bytes"]
        totals["descriptor_accounted"]+=d["packed_tree_accounted_bytes"];totals["frame_accounted"]+=f["packed_tree_accounted_bytes"]
        totals["frame_encoded"]+=f["frame_payload_bytes"];totals["frame_raw"]+=f["frame_raw_bytes"];totals["archive_bytes"]+=r["archive_bytes"]
        totals["physical_ticks"]+=len(dense["physical"]);totals["graph_reads"]+=len(dense["graph"])
        totals["actual_apical_updates"]+=dense["apical_stats"]["apical_replay_updates"]
        totals["accepted_transitions"]+=dense["transitions"]["accepted"];totals["native_swr_calls"]+=1;totals["corruption_rejected"]+=1
        totals["released_objects"]+=f["tensor_objects"]+a["tensor_objects"];totals["frame_materialized_rows"]+=frame["materialized_rows"]+archive["materialized_rows"]
        timings.append(dict(seed=r["seed"],order=r["order"],dense_seconds=r["dense_seconds"],arms=[{k:x[k] for k in ("mode","read_seconds","pack_seconds")} for x in r["arms"]]))
    return dict(status="AUDITED_NATIVE_EXACT_FRAMES_AND_ARCHIVE",source_sha256=rows[0]["source_sha256"],fixtures=len(rows),totals=totals,
                dense_accounted_saving=1-totals["frame_accounted"]/totals["dense_accounted"],
                descriptor_accounted_saving=1-totals["frame_accounted"]/totals["descriptor_accounted"],
                timings=timings,G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();result=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!="timings"},indent=2))
if __name__=="__main__":main()
