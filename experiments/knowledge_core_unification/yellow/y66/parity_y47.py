"""Exact observable native parity to original Y47 same seed and arm."""
import argparse,collections,hashlib,json
from pathlib import Path
def h(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def read(path):
    stages=collections.defaultdict(list);panels={};raw=hashlib.sha256()
    for l in path.open("rb"):
        raw.update(l);d=json.loads(l);s=d["stage"]
        if s=="panel":
            panels[d["tag"],d["key"]]={k:h(d[k])for k in ("actual","ranks","receipts","scoped","events","owner_after","sidecar_after")}
        if s in ("relation_ca3_write","relation_native_trace","native_pair_credit","relation_token_result","margin_guard","training","wave_anchor","population_gain"):
            if s=="population_gain":d={k:d[k]for k in ("before","after","authorized","gain","onset","source","kind","training")}
            stages[s].append(h(d))
    return raw.hexdigest(),stages,panels
def run(a,b):
    ha,A,P=read(a);hb,B,Q=read(b);assert set(P)==set(Q) and set(A)==set(B)
    stage={k:dict(original=len(A[k]),hardened=len(B[k]),identical=sum(x==y for x,y in zip(A[k],B[k])))for k in A}
    fields={k:sum(P[x][k]==Q[x][k]for x in P)for k in next(iter(P.values()))}
    assert all(v["identical"]==v["original"]==v["hardened"]for k,v in stage.items()if k!="wave_anchor")
    assert all(v==len(P)for k,v in fields.items()if k!="owner_after")
    return dict(original_raw_sha=ha,hardened_raw_sha=hb,arm=a.stem,stages=stage,panels=len(P),identical_panel_fields=fields,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("original",type=Path);p.add_argument("hardened",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    R=[run(a.original/f"3781-{arm}.jsonl",a.hardened/f"3781-{arm}.jsonl")for arm in ("stock","gain0")]
    with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
    for r in R:print(r)
if __name__=="__main__":main()
