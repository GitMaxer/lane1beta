"""Independent pairwise geometry check of the actual archived training stages."""
import argparse,base64,hashlib,json,itertools
from pathlib import Path
import numpy as np
def decode(r):
    raw=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==r["sha256"]
    return np.frombuffer(raw,dtype=np.dtype(r["dtype"])).astype(np.float64).reshape(r["shape"])
def check(path,expected):
    h=hashlib.sha256();bank={};q={};mesh={};decl={}
    for l in path.open("rb"):
        h.update(l);r=json.loads(l)
        if r["stage"]=="start":decl={d["source_id"]:d for d in r["source_declaration"]}
        elif r["stage"]=="relation_cleanup"and r["source_proposal"]and r["event_leaf"]["training"]:q[r["source"]]=decode(r["event_leaf"]["geometry"])
        elif r["stage"]=="relation_token_transport"and r["pos"]==0:mesh[r["source"]]=decode(r["actual_transmitted"])
        elif r["stage"]=="margin_guard"and r["role"]=="ONSET":
            sid=r["lesson_id"].split("-",2)[2];d=decl[sid];x=decode(r["feature"]);bank[sid]=(d["address"],d["context"]["literal"],q[sid],mesh[sid],x,x[384:512])
    assert h.hexdigest()==expected["raw_sha256"] and len(bank)==expected["scored_sources"]
    n=0;values=[[],[],[],[]]
    for a,b in itertools.combinations(bank.values(),2):
        if a[0]==b[0] and a[1]!=b[1]:
            n+=1
            for j,(x,y)in enumerate(zip(a[2:],b[2:])):
                norm=np.sqrt(float(np.dot(x,x))*float(np.dot(y,y)))
                if norm:values[j].append(float(x@y)/norm)
    for k,v in zip(("q","transmitted","onset_full","population"),values):
        ref=expected["last"][k]["same_anchor_other_context"]
        assert len(v)==ref["n"] and abs(sum(v)/len(v)-ref["mean"])<1e-12 and sum(x>.95 for x in v)==ref["near_1"]
    return dict(raw=path.name,raw_sha256=h.hexdigest(),same_anchor_pairs=n,independent_stages=4)
def main():
    p=argparse.ArgumentParser();p.add_argument("result",type=Path);p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    refs={x["raw"]:x for x in json.load(a.result.open())};rows=[check(x,refs[x.name])for x in a.raw]
    assert len(rows)==len(refs)
    with a.out.open("x")as f:json.dump(dict(status="INDEPENDENT_Y38_GEOMETRY_PASS",rows=rows,execution_permitted=False),f,indent=2,sort_keys=True);f.write("\n")
if __name__=="__main__":main()
