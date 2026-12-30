"""Known archived source-row numeric subsets, no fabricated source authority."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from evaluate import arr,Owner,dense_reference
from scorer import Plan
from full_bank import unpack,native_sdr
torch.set_num_threads(1)
def analyze(path,ref,folder):
    H=hashlib.sha256();queries={}
    for l in path.open("rb"):
        H.update(l);d=json.loads(l)
        if d["stage"]=="ca3_write":queries[d["selected"]]=(arr(d["q"]),torch.from_numpy(native_sdr(d["stimulus_ids"])))
    assert H.hexdigest()==ref["raw_sha256"]
    rows,A,U,digest=unpack((folder/ref["output"]).read_bytes());assert digest==ref["final_native_bank_digest"]
    P=torch.tensor(np.stack([r[1]for r in rows]));S=torch.tensor(np.stack([r[2]for r in rows]));A=torch.tensor(A);U=torch.tensor(U);plan=Plan(P,S,A,U)
    summary={}
    for size in (1,3):
        count=0;eq=0;maxerr=0.;timing={}
        def owner(ids):
            obj=Owner();obj.w_ca3_attractors=P[ids];obj.w_ca3_sdr=S[ids];obj.w_ca3_salience=A[ids];obj.sdr_column_usage=U;return obj
        # size=1 is known actual acquired writer row; size=3 synthetic
        # numeric candidate lists, never claimed authority.
        cases=[(i,q,sdr,[(i+j)%len(P)for j in range(size)])for i,(q,sdr)in queries.items()]
        for i,q,sdr,ids in cases:
            b=dense_reference(owner(ids),q,sdr,None);v=plan.score(q,sdr,mode="dense_cache",eligible=ids)
            count+=1;eq+=torch.equal(v["scores"],b["scores"])and torch.equal(v["top_ids"],torch.tensor(ids)[b["top_ids"]]);maxerr=max(maxerr,float((v["scores"]-b["scores"]).abs().max()))
        for mode in ("native_subset","dense_cache"):
            t=[]
            for _ in range(3):
                start=time.perf_counter()
                for i,q,sdr,ids in cases:
                    if mode=="native_subset":dense_reference(owner(ids),q,sdr,None)
                    else:plan.score(q,sdr,mode="dense_cache",eligible=ids)
                t.append(time.perf_counter()-start)
            timing[mode]=float(np.median(t))
        summary[str(size)]=dict(n=count,full_scores_top_exact=eq,max_abs_error=maxerr,median_seconds=timing)
    return dict(raw=path.name,actual_bank_digest=digest,subsets=summary,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    folder=Path(__file__).resolve().parents[1]/"y51"/"evidence";refs={x["raw"]:x for x in json.load((folder/"summary.json").open())}
    res=[analyze(path,refs[path.name],folder)for path in a.raw]
    with a.out.open("x")as f:json.dump(res,f,indent=2,sort_keys=True);f.write("\n")
    for x in res:print(x["raw"],x["subsets"])
if __name__=="__main__":main()
