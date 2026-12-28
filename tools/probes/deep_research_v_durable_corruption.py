#!/usr/bin/env python3
"""Actual persisted owner archives: bounded negative artifact controls."""
import argparse,hashlib,json,sys,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.research.durable_owner_history import DurableOwnerHistoryReader,HEADER,sha
from ziwago.organism.trainer_handoff import data_sha256
def reject(fn):
    try:fn()
    except (ValueError,TypeError,KeyError,struct.error):return True
    raise RuntimeError("invalid actual archive accepted")
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--work",type=Path,required=True);q.add_argument("--expected-manifest-sha256",required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    raw=(a.work/"trusted_manifest.json").read_bytes()
    if sha(raw)!=a.expected_manifest_sha256:raise RuntimeError("trusted manifest changed")
    m=json.loads(raw);rows=[]
    for o in m["records"]:
        for mode in ("full","split"):
            f=o["formats"][mode];p=a.work/f["file"];b=p.read_bytes();s=o["scope"];h=f["sha256"]
            r=DurableOwnerHistoryReader(b,s,h);j=len(r.frames)-1
            if data_sha256(r.frame(j))!=o["full_frame_sha256"][j]:raise RuntimeError("actual baseline restore")
            bad=b[:-1]+bytes([b[-1]^1]);header=HEADER.unpack_from(b);pos=HEADER.size+header[1]
            # Recomputed external digest only for controlled negative test:
            # original component receipt still rejects altered tensor payload.
            tensor=bytearray(b);tensor[pos+header[3]-1]^=1;tensor=bytes(tensor)
            cases=dict(corrupt=reject(lambda:DurableOwnerHistoryReader(bad,s,h)),truncated=reject(lambda:DurableOwnerHistoryReader(b[:-1],s,h)),foreign=reject(lambda:DurableOwnerHistoryReader(b,"0"*64,h)),bounded_file=reject(lambda:DurableOwnerHistoryReader(b,s,h,max_bytes=len(b)-1)),bounded_frame=reject(lambda:DurableOwnerHistoryReader(b,s,h,max_decoded_bytes=1).frame(j)),bounded_manifest=reject(lambda:DurableOwnerHistoryReader(b,s,h,max_meta=10)),bounded_frames=reject(lambda:DurableOwnerHistoryReader(b,s,h,max_frames=1)),forged_component=reject(lambda:DurableOwnerHistoryReader(tensor,s,sha(tensor))),index=reject(lambda:r.frame(len(r.frames))))
            if sha(p.read_bytes())!=h or data_sha256(r.frame(j))!=o["full_frame_sha256"][j]:raise RuntimeError("negative checks altered original")
            rows.append(dict(width=o["width"],index=o["index"],format=mode,actual_archive_sha256=h,checks=cases))
    a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/"summary.json").write_text(json.dumps(dict(records=rows,manifest_sha256=a.expected_manifest_sha256,release_permitted=False),indent=2,allow_nan=False)+"\n")
    print(len(rows),sum(len(x["checks"]) for x in rows),flush=True)
if __name__=="__main__":main()
