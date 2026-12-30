"""Independent native Bank fingerprint reconstruction using actual archived rows."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from writer import Bank
from full_bank import unpack
torch.set_num_threads(1)
def arr(r):
    raw=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==r["sha256"]
    return torch.tensor(np.frombuffer(raw,np.float32).reshape(r["shape"]).copy())
def audit(path,root,ref):
    H=hashlib.sha256();b=Bank();b.sdr_column_usage.fill_(1)
    pending=None;n=0
    for l in path.open("rb"):
        H.update(l);d=json.loads(l)
        if d["stage"]=="relation_ca3_write":pending=d
        elif d["stage"]=="ca3_write":
            assert pending and pending["source"]==d["key"]and pending["row"]==d["selected"]and b.digest()==pending["bank_before"]
            p=arr(d["pole_after"]);s=arr(d["sdr_after"]);i=d["selected"];a=torch.tensor([d["salience_after"]],dtype=torch.float32)
            x=b._compute_cortical_sdr2048(d["stimulus_ids"],False);y=b._compute_cortical_sdr2048(d["response_content_ids"],False)
            bi=torch.clamp(x+.95*y,max=1.2);b.sdr_column_usage.add_((bi>0).float()*.25)
            if i==len(b.w_ca3_attractors):
                assert torch.equal(s,bi);b.w_ca3_attractors=torch.cat((b.w_ca3_attractors,p[None]));b.w_ca3_sdr=torch.cat((b.w_ca3_sdr,s[None]));b.w_ca3_salience=torch.cat((b.w_ca3_salience,a))
            else:
                assert torch.equal(s,torch.maximum(b.w_ca3_sdr[i],bi));b.w_ca3_attractors[i]=p;b.w_ca3_sdr[i]=s;b.w_ca3_salience[i]=a[0]
            assert b.digest()==pending["bank_after"];n+=1;pending=None
    assert H.hexdigest()==ref["raw_sha256"]and b.digest()==ref["final_native_bank_digest"]and 2*n==ref["actual_write_digests"]
    payload=(root/ref["output"]).read_bytes();assert hashlib.sha256(payload).hexdigest()==ref["payload_sha256"]
    rows,A,U,h=unpack(payload);assert h==b.digest()
    assert np.stack([r[1]for r in rows]).tobytes()==b.w_ca3_attractors.numpy().tobytes()and np.stack([r[2]for r in rows]).tobytes()==b.w_ca3_sdr.numpy().tobytes()and A.tobytes()==b.w_ca3_salience.numpy().tobytes()and U.tobytes()==b.sdr_column_usage.numpy().tobytes()
    return dict(raw=path.name,native_bank_hash_checks=2*n,exact_final_bank_digest=h,raw_sha256=H.hexdigest())
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--outdir",type=Path,required=True);a=p.parse_args()
    refs={v["raw"]:v for v in json.load((a.outdir/"summary.json").open())};rows=[audit(x,a.outdir,refs[x.name])for x in a.raw]
    assert len(rows)==len(refs)
    with (a.outdir/"audit.json").open("x")as f:json.dump(dict(status="INDEPENDENT_Y51_EXACT_NATIVE_BANK_PASS",rows=rows,execution_permitted=False),f,indent=2,sort_keys=True);f.write("\n")
if __name__=="__main__":main()
