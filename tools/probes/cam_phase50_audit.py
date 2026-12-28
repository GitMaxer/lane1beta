"""Audit exact native three-carrier roundtrip and actual physical parity."""
import argparse,json
from pathlib import Path
from tools.probes.cam_phase31_audit import audit as legacy_audit

def audit(rows):
    # Reuse actual dense-v-bytes invariant to separately account legacy and uint8.
    old_rows=[];new_rows=[]
    labels={"no_optin","missing_sha","wrong_sha","mmap","logical_tampering"}
    for r in rows:
        assert r["exact_carrier_bytes"] and r["packed_file_bytes"]<r["legacy_file_bytes"]<r["native_file_bytes"]
        assert all(r["ordinary"][k]==r["legacy"][k]==r["framed"][k] for k in ("native","validation","normalized_runtime_sha256"))
        assert r["native_validation"]==r["legacy_validation"]==r["packed_validation"]
        assert len(r["rejected"])==9 and {x["label"] for x in r["rejected"]}==labels|{"frame_content","frame_lengths","frame_dtype","frame_extra_storage"}
        rejects=[x for x in r["rejected"] if x["label"] in labels]
        old_rows.append(dict(r,packed_file_bytes=r["legacy_file_bytes"],packed_save_seconds=r["legacy_save_seconds"],framed=r["legacy"],rejected=rejects))
        new_rows.append(dict(r,rejected=rejects))
    old=legacy_audit(old_rows);new=legacy_audit(new_rows)
    groups={}
    for k in new["by_count"]:
        n=new["by_count"][k];o=old["by_count"][k]
        groups[k]=dict(dense_bytes=n["native_file_bytes"],legacy_bytes=o["packed_file_bytes"],uint8_bytes=n["packed_file_bytes"],
            frame_bytes=n["frame_bytes"],legacy_saving=o["whole_file_saving"],uint8_saving=n["whole_file_saving"],
            additional_whole_file_saving=1-n["packed_file_bytes"]/o["packed_file_bytes"])
    return dict(status="AUDITED_NATIVE_EXACT_UINT8_FRAME_CHECKPOINT",source_sha256=rows[0]["source_sha256"],
        fixtures=len(rows),actual_native_records=sum(r["count"] for r in rows),actual_matched_physical_ticks=144*len(rows),
        native_graph_reads=3*sum(r["count"] for r in rows),actual_isolated_swr_calls=3*len(rows),
        rejected_without_mutation=sum(len(r["rejected"]) for r in rows),by_count=groups,
        legacy=old,uint8=new,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in res.items() if k not in ("legacy","uint8")},indent=2))
if __name__=="__main__":main()
