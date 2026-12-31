"""Reconstruct every archived actual write's full 4-tensor owner-bank digest."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
from full_bank import bank_digest,native_sdr,pack,unpack
def arr(r):
    raw=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==r["sha256"]
    return np.frombuffer(raw,np.float32).reshape(r["shape"]).copy()
def evaluate(path,root,y50):
    H=hashlib.sha256();P=np.empty((0,64),np.float32);S=np.empty((0,2048),np.float32);A=np.empty(0,np.float32);U=np.ones(2048,np.float32)
    cnt=0;pending=None
    for l in path.open("rb"):
        H.update(l);d=json.loads(l)
        if d["stage"]=="relation_ca3_write":
            pending=d
        elif d["stage"]=="ca3_write":
            assert pending is not None and pending["source"]==d["key"]and pending["row"]==d["selected"]
            assert bank_digest(P,S,A,U)==pending["bank_before"]
            i=d["selected"];p=arr(d["pole_after"]);s=arr(d["sdr_after"]);a=np.float32(d["salience_after"])
            bi=np.minimum(native_sdr(d["stimulus_ids"])+np.float32(.95)*native_sdr(d["response_content_ids"]),np.float32(1.2))
            U+=(bi>0).astype(np.float32)*np.float32(.25)
            if i==len(P):
                assert s.tobytes()==bi.tobytes();P=np.concatenate((P,p[None]));S=np.concatenate((S,s[None]));A=np.append(A,a)
            else:
                assert np.maximum(S[i],bi).tobytes()==s.tobytes();P[i]=p;S[i]=s;A[i]=a
            exact=bank_digest(P,S,A,U);assert exact==pending["bank_after"];pending=None
            cnt+=1
    ref=y50[path.name];assert H.hexdigest()==ref["raw_sha256"]and cnt==ref["actual_writes"]and len(P)==ref["actual_numeric_rows"]
    num=(Path(__file__).resolve().parents[1]/"y50"/"evidence"/ref["output"]).read_bytes()
    blob,meta=pack(num,A,U,exact);rows,a,u,h=unpack(blob)
    assert h==exact and a.tobytes()==A.tobytes()and u.tobytes()==U.tobytes()and np.stack([r[1]for r in rows]).tobytes()==P.tobytes()and np.stack([r[2]for r in rows]).tobytes()==S.tobytes()
    f=root/(path.stem+".bank.bin");f.write_bytes(blob)
    dense=P.nbytes+S.nbytes+A.nbytes+U.nbytes
    return dict(raw=path.name,raw_sha256=H.hexdigest(),actual_rows=len(P),actual_write_digests=2*cnt,final_native_bank_digest=exact,dense_bytes=dense,compressed_bytes=len(blob),ratio=1-len(blob)/dense,payload_sha256=hashlib.sha256(blob).hexdigest(),output=f.name,codec=meta,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--outdir",type=Path,required=True);a=p.parse_args()
    a.outdir.mkdir(exist_ok=True);ref={x["raw"]:x for x in json.load((Path(__file__).resolve().parents[1]/"y50"/"evidence"/"summary.json").open())}
    res=[evaluate(x,a.outdir,ref)for x in a.raw]
    with (a.outdir/"summary.json").open("x")as f:json.dump(res,f,indent=2,sort_keys=True);f.write("\n")
    for x in res:print(x["raw"],x["actual_write_digests"],x["dense_bytes"],x["compressed_bytes"],x["ratio"],x["codec"])
if __name__=="__main__":main()
