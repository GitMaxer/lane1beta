"""Lossless per-seed native logs and a readable compact publication summary."""
import argparse,gzip,json
from pathlib import Path
from hashlib import sha256
from native_audit import summarize
def pack(rawpath,out,prefix):
    raw=Path(rawpath).read_bytes();lines=raw.splitlines(keepends=True)
    s=summarize(rawpath);out=Path(out)
    shards=[]
    for seed in sorted({json.loads(l)["seed"] for l in lines}):
        rr=b"".join(l for l in lines if json.loads(l)["seed"]==seed)
        z=gzip.compress(rr,mtime=0);p=out/f"{prefix}_seed{seed}.jsonl.gz";p.write_bytes(z)
        shards.append(dict(seed=seed,file=p.name,raw_sha256=sha256(rr).hexdigest(),
            compressed_sha256=sha256(z).hexdigest(),raw_bytes=len(rr)))
    # Raw logs preserve all full receipts. This summary retains actual per-arm
    # outputs and physical metrics but removes duplicate per-input metadata.
    result={k:v for k,v in s.items() if k not in ("seeds","artifact_sha256")}
    result["shards"]=shards;result["seeds"]=[]
    for a in s["seeds"]:
        r={k:v for k,v in a.items() if k not in ("profiles","typing_cases","modes")}
        r["known_profile_count"]=sum(bool(v and any(v["known"])) for v in a["profiles"].values())
        r["modes"]=[]
        for m in a["modes"]:
            q={k:v for k,v in m.items() if k not in ("eval","train")}
            q["train"]={}
            for st,x in m["train"].items():
                q["train"][st]={k:v for k,v in x.items() if k!="branch"}
                q["train"][st]["branch_calls"]=x["branch"]["calls"]
            q["eval"]={st:{k:v for k,v in x.items() if k!="observed"} for st,x in m["eval"].items()}
            for st in ("after_A","after_B"):
                q["eval"][st]["observed"]=[dict(case=z["case"],out=z["output"],finish=z["finish"],exact=z["completed_correct"]) for z in m["eval"][st]["observed"]]
            r["modes"].append(q)
        result["seeds"].append(r)
    p=out/f"{prefix}_summary.json";p.write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n")
    # Verify lossless concatenation in the seed order in which the run emitted.
    assert b"".join(gzip.decompress((out/x["file"]).read_bytes()) for x in shards)==raw
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("raw");p.add_argument("out");p.add_argument("prefix")
    a=p.parse_args();pack(a.raw,a.out,a.prefix)
