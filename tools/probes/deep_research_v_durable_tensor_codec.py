#!/usr/bin/env python3
"""Compare bounded exact codec search on actual persisted native owner histories."""
import argparse,hashlib,json,time,sys,collections,statistics,os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_durable_owner_history import streams,make,drive_step,sha,save
from ziwago.research.durable_owner_history import DurableOwnerHistoryReader,pack
from ziwago.research.resource_owner_checkpoint import ResourceOwnerCheckpoint,reconstruct
from ziwago.cortex.moe_cortex import load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(a):
    src=streams(a);mb=(a.work/"trusted_manifest.json").read_bytes()
    if sha(mb)!=a.expected_manifest_sha256:raise RuntimeError("actual native producer receipt")
    manifest=json.loads(mb)
    result=[]
    for o in manifest["records"]:
        idx,x=src[o["ordinal"]]
        if idx!=o["index"] or data_sha256(x)!=o["input_sha256"]:raise RuntimeError("actual input identity")
        m=o["formats"]["split"];reader=DurableOwnerHistoryReader.from_file(a.work/m["file"],o["scope"],m["sha256"]);frames=[]
        for i,k in enumerate(reader.frames):
            z=ResourceOwnerCheckpoint(o["scope"],reader.tensor.frame(i),reader.resource.frame(i),k["partial_sha256"],k["resource_sha256"],k["full_sha256"],k["receipt_sha256"])
            reconstruct(z,o["scope"],z.receipt_sha256);frames.append(z)
        row=dict(width=o["width"],index=o["index"],source_manifest_sha256=a.expected_manifest_sha256,formats={})
        for mode in ("full","split"):
            if mode not in o["formats"]:raise RuntimeError("baseline source")
            arm={}
            for policy in (("baseline","delta","search_delta") if a.delta_depth else ("baseline","search")):
                t=time.perf_counter_ns();b=pack(frames,o["scope"],split=mode=="split",payload_codec_search=policy in ("search","search_delta"),max_delta_depth=a.delta_depth if "delta" in policy else 0);enc=time.perf_counter_ns()-t
                if policy=="baseline" and sha(b)!=o["formats"][mode]["sha256"]:raise RuntimeError("equal format baseline drift")
                t=time.perf_counter_ns();rr=DurableOwnerHistoryReader(b,o["scope"],sha(b));start_ns=time.perf_counter_ns()-t
                times=[]
                for j in reversed(range(len(frames))):
                    t=time.perf_counter_ns();tree=rr.frame(j);times.append(time.perf_counter_ns()-t)
                    if data_sha256(tree)!=o["full_frame_sha256"][j]:raise RuntimeError("actual codec frame mismatch")
                c=[next(z for z in o["continuations"] if z["phase"]==kind) for kind in ("before_morph","after_morph")]
                for z in c:
                    s=make(x,o["width"],o["seed"]);load_runtime_tree(s,rr.frame(z["frame"]),_reuse_current_tensors=True,_remove_missing_attributes=True)
                    if drive_step(s,x,z["source_index"])!={k:z[k] for k in ("drive_sha256","next_sha256","source_index")}:raise RuntimeError("actual codec continuation drift")
                arm[policy]=dict(bytes=len(b),encode_ns=enc,reader_ns=start_ns,random_seek_ns=sum(times),median_seek_ns=int(statistics.median(times)),frames=len(frames),extra_continuations=len(c),codecs=dict(collections.Counter(v[0]["codec"] for v in rr.tensor.records.values())),sha256=sha(b))
            row["formats"][mode]=arm
        result.append(row)
    a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/"summary.json").write_text(json.dumps(dict(records=result,release_permitted=False),indent=2,allow_nan=False)+"\n")
    print(len(result),flush=True)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--work",type=Path,required=True);q.add_argument("--records",type=int,default=16);q.add_argument("--offset",type=int,default=0);q.add_argument("--acoustic",action="store_true");q.add_argument("--expected-manifest-sha256",required=True);q.add_argument("--delta-depth",type=int,default=0);a=q.parse_args();torch.set_num_threads(1);run(a)
if __name__=="__main__":main()
