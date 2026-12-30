"""Archived actual CA3 source query vectors; frozen score-path benchmark."""
import argparse,base64,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from full_bank import unpack,native_sdr
from scorer import Plan
from ziwago.cognition.language.parts.readout_math import ReadoutMath
torch.set_num_threads(1)
class Owner:pass
def arr(r):
    raw=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==r["sha256"]
    return torch.tensor(np.frombuffer(raw,np.float32).reshape(r["shape"]).copy())
def native(owner,q,sdr,recent):
    v,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(owner,q,sdr,recent_poles=recent)
    ids=[next(i for i,row in enumerate(owner.w_ca3_attractors)if row.data_ptr()==p.data_ptr())for score,p in poles]
    return ids,[s for s,p in poles],owner.last_top_pole_idx,owner.last_ca3_no_match
def dense_reference(owner,q,sdr,recent):
    P,S,A,U=owner.w_ca3_attractors,owner.w_ca3_sdr,owner.w_ca3_salience,owner.sdr_column_usage
    norm=torch.nn.functional.normalize(q,dim=0);cos=(P@norm).clamp(min=0.)
    idf=1./torch.sqrt(U);qw=torch.nn.functional.normalize(sdr*idf+1e-8,dim=0)
    W=S*idf;v=(W@qw)/W.norm(p=2,dim=1).clamp(min=1e-8);raw=v>.0125;v=torch.where(cos>.01,v,torch.zeros_like(v))
    score=(cos*(.30+.25*(v>.0125).float())+.60*v)*(1.+.15*torch.tanh(A-1.))
    if recent:
        for rp in recent[-3:]:score=torch.where(((P@torch.nn.functional.normalize(rp,dim=0))>.92)&(v<.155),score*.45,score)
    top,ids=torch.topk(score,k=min(3,len(score)))
    return dict(scores=score,drive=v,raw=raw,top_scores=top,top_ids=ids,no_match=bool(top[0]<.12))
def analyze(path,ref,folder):
    H=hashlib.sha256();queries={}
    for l in path.open("rb"):
        H.update(l);d=json.loads(l)
        if d["stage"]=="ca3_write":queries[d["selected"]]=(arr(d["q"]),torch.from_numpy(native_sdr(d["stimulus_ids"])))
    assert H.hexdigest()==ref["raw_sha256"]
    blob=(folder/ref["output"]).read_bytes();assert hashlib.sha256(blob).hexdigest()==ref["payload_sha256"]
    rows,A,U,digest=unpack(blob);assert digest==ref["final_native_bank_digest"]and set(queries)==set(range(len(rows)))
    P=torch.tensor(np.stack([r[1]for r in rows]));S=torch.tensor(np.stack([r[2]for r in rows]));A=torch.tensor(A);U=torch.tensor(U)
    owner=Owner();owner.w_ca3_attractors=P;owner.w_ca3_sdr=S;owner.w_ca3_salience=A;owner.sdr_column_usage=U
    plan=Plan(P,S,A,U)
    counts={m:dict(n=0,top_exact=0,raw_scores_exact=0,all_scores_exact=0,sdr_masks_exact=0,decision_exact=0,max_abs_error=0.)for m in ("dense_cache","sparse32","sparse64")}
    for i,(q,sdr)in queries.items():
        for recent in (None,[P[(i+j)%len(P)]for j in range(3)]):
            ids,scores,best,nomatch=native(owner,q,sdr,recent);base=dense_reference(owner,q,sdr,recent)
            assert ([]if base["no_match"]else base["top_ids"].tolist())==ids and ([]if base["no_match"]else base["top_scores"].tolist())==scores
            for mode in counts:
                r=plan.score(q,sdr,recent,mode);d=counts[mode];d["n"]+=1
                got=[]if r["no_match"]else r["top_ids"].tolist();v=[]if r["no_match"]else r["top_scores"].tolist()
                d["top_exact"]+=got==ids;d["raw_scores_exact"]+=got==ids and v==scores
                d["decision_exact"]+=(got[0]if got else -1)==best
                d["all_scores_exact"]+=torch.equal(r["scores"],base["scores"])
                d["sdr_masks_exact"]+=torch.equal(r["raw"],base["raw"])and torch.equal(r["drive"]>.0125,base["drive"]>.0125)and torch.equal(r["drive"]<.155,base["drive"]<.155)
                d["max_abs_error"]=max(d["max_abs_error"],float((base["scores"]-r["scores"]).abs().max()))
                if mode=="dense_cache":assert torch.equal(r["scores"],base["scores"])and got==ids and v==scores
    # Full numeric native computation, same frozen owner, all source queries.
    # This is isolated score-path only; source-specific authority remains external.
    timings={}
    for label in ("native","dense_cache","sparse32","sparse64"):
        samples=[]
        for _ in range(3):
            start=time.perf_counter()
            for q,sdr in queries.values():
                if label=="native":dense_reference(owner,q,sdr,None)
                else:plan.score(q,sdr,None,label)
            samples.append(time.perf_counter()-start)
        timings[label]=float(np.median(samples))
    return dict(raw=path.name,actual_bank_digest=digest,rows=len(rows),scores=counts,median_seconds=timings,numeric_query_count=len(queries),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    folder=Path(__file__).resolve().parents[1]/"y51"/"evidence";refs={x["raw"]:x for x in json.load((folder/"summary.json").open())}
    res=[analyze(path,refs[path.name],folder)for path in a.raw]
    with a.out.open("x")as f:json.dump(res,f,indent=2,sort_keys=True);f.write("\n")
    for x in res:print(x["raw"],x["scores"],x["median_seconds"])
if __name__=="__main__":main()
