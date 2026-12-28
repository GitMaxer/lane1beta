"""Audit exact native behavior and actual resident packed tensor accounting."""
import argparse,json,statistics
from pathlib import Path


def audit(rows):
    totals=dict(fixtures=len(rows),records=0,dense_tensor_bytes=0,packed_payload_bytes=0,
                dense_tree_accounted=0,packed_tree_accounted=0,source_objects=0,source_objects_live=0,
                physical_ticks=0,graph_reads=0,native_swr_calls=0,swr_accepted_transitions=0,
                actual_apical_updates=0,materialized_rows=0)
    timings=[]
    for r in rows:
        dense,packed=r["native_dense"],r["native_packed"]
        assert dense==packed and r["exact_match"]
        s=r["storage"]
        assert s["exact_sha256"]==packed["final_bank_sha256"] and not s["dense_tensor_objects_still_live"]
        assert s["packed_tensor_payload_bytes"]==sum(s["packed_codec_payload_bytes"].values())
        assert s["tensor_objects"]==sum(s["packed_codec_counts"].values())
        assert packed["swr"]["swr_gate_open"] and len(packed["physical"])==48
        totals["records"]+=s["records"];totals["dense_tensor_bytes"]+=s["dense_tensor_storage_bytes"];totals["packed_payload_bytes"]+=s["packed_tensor_payload_bytes"]
        totals["dense_tree_accounted"]+=s["dense_tree_accounted_bytes"];totals["packed_tree_accounted"]+=s["packed_tree_accounted_bytes"]
        totals["source_objects"]+=s["tensor_objects"];totals["source_objects_live"]+=s["dense_tensor_objects_still_live"]
        totals["physical_ticks"]+=len(packed["physical"]);totals["graph_reads"]+=len(packed["graph"])
        totals["native_swr_calls"]+=1;totals["swr_accepted_transitions"]+=packed["transitions"]["accepted"]
        totals["actual_apical_updates"]+=packed["apical_stats"]["apical_replay_updates"]
        totals["materialized_rows"]+=r["materialized_rows"]
        timings.append(dict(seed=r["seed"],dense_seconds=r["dense_seconds"],packed_seconds=r["packed_seconds"],pack_seconds=r["pack_seconds"]))
    return dict(status="AUDITED_ACTUAL_PACKED_EPISODE_BANK",source_sha256=rows[0]["source_sha256"],totals=totals,
                packed_tensor_payload_saving=1-totals["packed_payload_bytes"]/totals["dense_tensor_bytes"],
                accounted_tree_saving=1-totals["packed_tree_accounted"]/totals["dense_tree_accounted"],
                timings=timings,G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();result=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
