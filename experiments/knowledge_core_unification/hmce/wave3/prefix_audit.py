"""Partial native output diagnostic; first-token/prefix is NOT acquisition."""
import argparse,gzip,json
from pathlib import Path
from collections import Counter
def run(path):
    b=Path(path).read_bytes();raw=gzip.decompress(b) if path.endswith(".gz") else b
    cases={};rows=[]
    for r in map(json.loads,raw.splitlines()):
        if r["stage"]=="start":cases[r["seed"]]={c["id"]:c for c in r["cases"]}
        if r["stage"] not in ("after_A","after_B"):continue
        targets=cases[r["seed"]];counts=Counter();fam={}
        for c in r["report"]["rows"]:
            t=targets[c["case_id"]]["targets"];out=c["decision_ids"];n=0
            for x,y in zip(t,out):
                if x!=y:break
                n+=1
            q=fam.setdefault(c["family_id"],Counter())
            for d in (counts,q):
                d["cases"]+=1;d["first_exact"]+=n>=1;d["two_prefix_exact"]+=n>=2;d["complete_prefix_exact"]+=n==len(t)
                d["complete_answer_EOS"]+=c["completed_correct"]
        rows.append(dict(seed=r["seed"],mode=r["mode"],stage=r["stage"],counts=dict(counts),
                         families={k:dict(v) for k,v in fam.items()},
                         distinct_outputs=len(set(c["observed_output"] for c in r["report"]["rows"]))))
    return rows
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("raw");a=p.parse_args()
    print(json.dumps(run(a.raw),indent=2,sort_keys=True))
