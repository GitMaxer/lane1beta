"""Lossless archived actual final CA3 numeric bank compression."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from pole_sdr_codec import Row,encode,decode,apply_factors
torch.set_num_threads(1)
def arr(r):
    raw=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==r["sha256"]
    return np.frombuffer(raw,np.float32).reshape(r["shape"]).copy()
def analyze(path,outdir):
    H=hashlib.sha256();geometry={};rows={};total=0;counts={}
    for l in path.open("rb"):
        H.update(l);r=json.loads(l)
        if r["stage"]=="relation_cleanup"and r["source_proposal"]and r["event_leaf"]["training"]:
            f=r["event_leaf"];geometry[r["source"]]=(tuple(f["stable_key"]),arr(f["anchor"]),arr(f["geometry"]))
        elif r["stage"]=="ca3_write":
            sid=r["key"];key,anchor,q=geometry[sid];pole=arr(r["pole_after"]);sdr=arr(r["sdr_after"]);z=torch.tensor(q);factors=[]
            if q.tobytes()!=pole.tobytes():
                for _ in range(2):
                    factor=np.float32(z.norm().item());factors.append(float(factor));z=torch.nn.functional.normalize(z,dim=0)
                    assert z.numpy().tobytes()==apply_factors(q,factors).tobytes()
                    if z.numpy().tobytes()==pole.tobytes():break
            row=Row(key,anchor,q,pole,sdr,tuple(factors));rows[r["selected"]]=row;total+=1
            label=len(factors)if apply_factors(q,factors).tobytes()==pole.tobytes()else"raw"
            counts[str(label)]=counts.get(str(label),0)+1
        elif r["stage"]=="terminal":terminal=r
    assert terminal["status"]=="COMPLETE" and set(rows)==set(range(len(rows)))
    audit_root=Path(__file__).resolve().parents[1]
    matches=[p for d in ("y24","y34","y36")for p in (audit_root/d/"evidence").glob(path.stem+".audit.json")]
    assert len(matches)==1
    audit=json.loads(matches[0].read_text());assert audit["raw_sha256"]==H.hexdigest()and audit["status"].startswith("INDEPENDENT")
    source=[rows[i]for i in range(len(rows))];blob,meta=encode(source);rest=decode(blob)
    assert len(rest)==len(source)and all(a.key==key and a.pole.tobytes()==p.tobytes()and a.sdr.tobytes()==s.tobytes()for a,(key,p,s)in zip(source,rest))
    f=outdir/(path.stem+".numeric.bin");f.write_bytes(blob)
    dense=sum(a.pole.nbytes+a.sdr.nbytes for a in source)
    return dict(raw=path.name,raw_sha256=H.hexdigest(),actual_numeric_rows=len(source),actual_writes=total,actual_write_normalization_counts=counts,full_pole_and_sdr_bytes=dense,compressed_bytes=len(blob),ratio=1-len(blob)/dense,codec=meta,payload_sha256=hashlib.sha256(blob).hexdigest(),output=f.name,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--outdir",type=Path,required=True);a=p.parse_args()
    a.outdir.mkdir(exist_ok=True);res=[analyze(path,a.outdir)for path in a.raw]
    with (a.outdir/"summary.json").open("x")as f:json.dump(res,f,indent=2,sort_keys=True);f.write("\n")
    for x in res:print(x["raw"],x["actual_numeric_rows"],x["full_pole_and_sdr_bytes"],x["compressed_bytes"],x["ratio"],x["codec"])
if __name__=="__main__":main()
