"""Independent audit of native guarded equal-budget second recovery."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from tools.probes.cam_epistemic_yoked_audit import audit as audit_yoke
from tools.probes.cam_terminal_margin_certificate_audit import audit_certificate
from tools.probes.cam_epistemic_transfer_audit import state_reference


def audit(raw):
    rows=audit_yoke(raw)
    for f,summary in zip(raw["fixtures"],rows,strict=True):
        assert f["seed"]==summary["seed"] and f["initial_restored"]
        w=np.asarray(f["start_projector"],np.float64);post=np.asarray(f["projector"],np.float64)
        fit={(r["key"],r["world"]):r for r in f["fit"]};vocab=f["fit"][0]["observed"][0]["vocab"]
        X=[];Y=[];T=[];tlog=[]
        for j,k,p in f["selected"]:
            r=fit[j,k];o=r["conditional"][p];assert j in f["train_keys"] and o["eventful"]
            X.append(o["feature"]);Y.append(vocab.index(r["target"] if p==0 else f["eos_id"]))
        for j,k,p in f["protected"]:
            r=fit[j,k];o=r["conditional"][p];assert j in f["train_keys"] and p==1 and o["eventful"] and o["argmax"]==f["eos_id"]
            T.append(o["feature"]);tlog.append(o["logits"])
        summary["certificate"]=audit_certificate(w,post,np.asarray(X,np.float64),np.asarray(Y),np.asarray(T,np.float64),vocab.index(f["eos_id"]),f["update"],expected_terminal_logits=tlog)
        assert summary["certificate"]["writes"]==1
        for r in f["fit"]:
            assert len(r["warm"])==4 and len(r["conditional"])==2 and len(r["cues"])==len(r["observed"])+2
            summary["rollouts"]+=1
            summary["physical_ticks"]+=4+r["free"]["physical_ticks"]+r["conditional"][-1]["ticks"][-1]-r["warm"][-1]["tick"]
            for o,c in zip(r["observed"]+r["conditional"],r["cues"],strict=True):
                assert c["state"]==state_reference(c)
                assert set(o["sources"])<=set(r["decision"]["allowed_ids"]) and o["sources"]==c["source_ids"]
                if o["eventful"]:assert np.max(np.abs(np.asarray(o["feature"],np.float64)@w-o["logits"]))<2e-5
            for o,d in zip(r["observed"],r["free"]["raw_decisions"],strict=True):
                assert o["eventful"]==d["eventful"] and o["logits_sha256"]==d["raw_logits_sha256"]
                for frame in d["delivery"]["frames"]:assert frame["destination_cells"]==256;summary["decoder_frames"]+=1
        for row in f["rows"]:
            for stage in [row["first"],*row["second"].values()]:
                for o in stage["observed"]:
                    if o["eventful"]:assert np.max(np.abs(np.asarray(o["feature"],np.float64)@post-o["logits"]))<2e-5
        summary["installed_projector_sha256"]=f["update"]["projector_after_sha256"]
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_GUARDED_YOKED_RECOVERY_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],[(x["key"],x["world"],{m:(z["state"],z["output"],z["completed_correct"]) for m,z in x["stages"].items()}) for x in r["pairs"]])
if __name__=="__main__":main()
