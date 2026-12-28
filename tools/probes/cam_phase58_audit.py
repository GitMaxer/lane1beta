"""Audit exact native ephemeral eligibility payload parity and byte accounts."""
import argparse,json,math
from pathlib import Path
def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    total=dict(actual_frames=0,actual_consumed=0,actual_unused=0,actual_source_released=0,raw_payload_bytes=0,packed_payload_bytes=0,
        actual_matched_learning_ticks=0,actual_matched_evaluation_ticks=0)
    samples=[]
    for r in rows:
        a,b=r["arms"]["observe"],r["arms"]["packed"];p=r["actual_native_training_pilot"]
        assert a["normalized_post_sha256"]==b["normalized_post_sha256"] and a["evaluation"]["results"]==b["evaluation"]["results"]
        paths=r["normalization_paths"];changed=r["actual_differing_paths"]
        assert all(path in paths for path in changed)
        for path in paths:
            stamp=len(path)==4 and path[:2]==["core","language_memory_records"] and type(path[2]) is int and path[3]=="observed_at"
            identity=len(path)==7 and path[:4]==["core","_apical_episode_cache","memory_stamp","items"] and type(path[4]) is int and path[5]=="items" and path[6] in (1,2,5)
            assert stamp or identity
        assert all(p==["protected_witness","observed_language_records"] for p in r["quiet_differing_paths"])
        qa=a["evaluation"]["settled"];qb=b["evaluation"]["settled"]
        assert {k:v for k,v in qa.items() if k!="protected_witness"}=={k:v for k,v in qb.items() if k!="protected_witness"}
        assert {k:v for k,v in qa["protected_witness"].items() if k!="observed_language_records"}=={k:v for k,v in qb["protected_witness"].items() if k!="observed_language_records"}
        assert qa["protected_owners_unchanged"] and qb["protected_owners_unchanged"]
        assert a["training"]["credit_receipts"]==b["training"]["credit_receipts"]
        assert a["training"]["physical_receipts"]==b["training"]["physical_receipts"]
        assert a["training"]["query_receipts"]==b["training"]["query_receipts"]
        assert a["training"]["physical_ticks"]==b["training"]["physical_ticks"]==p["physical_ticks"]
        assert [x["frame_tick_ids"] for x in a["training"]["physical_receipts"]]==[x["frame_tick_ids"] for x in b["training"]["physical_receipts"]]
        s=dict(frames=0,consumed=0,released=0,raw_bytes=0,carrier_bytes=0)
        for x,y in zip(a["rows"],b["rows"],strict=True):
            assert {k:v for k,v in x.items() if k not in ("mode","sources_released")}=={k:v for k,v in y.items() if k not in ("mode","sources_released")}
            assert y["zonal_bytes"]==4*math.prod(y["shapes"][0]) and y["recurrent_bytes"]==4*math.prod(y["shapes"][1])
            assert y["carrier_bytes"]<=y["zonal_bytes"]+y["recurrent_bytes"]
            if y["consumed"]:assert y["decode_exact"]
            s["frames"]+=1;s["consumed"]+=y["consumed"];s["released"]+=y["sources_released"] is True
            s["raw_bytes"]+=y["zonal_bytes"]+y["recurrent_bytes"];s["carrier_bytes"]+=y["carrier_bytes"]
        total["actual_frames"]+=s["frames"];total["actual_consumed"]+=s["consumed"];total["actual_unused"]+=s["frames"]-s["consumed"]
        total["actual_source_released"]+=s["released"];total["raw_payload_bytes"]+=s["raw_bytes"];total["packed_payload_bytes"]+=s["carrier_bytes"]
        total["actual_matched_learning_ticks"]+=2*p["physical_ticks"];total["actual_matched_evaluation_ticks"]+=a["evaluation"]["physical_ticks"]+b["evaluation"]["physical_ticks"]
        samples.append(dict(seed=r["seed"],normalization_count=len(paths),actual_differences=len(changed),normalized_post_sha256=a["normalized_post_sha256"],**s))
    return dict(status="AUDITED_NATIVE_EXACT_PHYSICAL_ELIGIBILITY_CARRIER",source_sha256=rows[0]["source_sha256"],samples=samples,totals=total,
        payload_saving=1-total["packed_payload_bytes"]/total["raw_payload_bytes"],G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
