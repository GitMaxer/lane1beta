"""Inventory an aborted matched owner, not a qualification of completion."""
import argparse,collections,hashlib,json
from pathlib import Path
FIELDS=("actual","ranks","events","receipts","scoped","owner_after","sidecar_after")
def compact(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def scan(path):
    digest=hashlib.sha256();counts=collections.Counter();tags=collections.Counter();panels={};term=None;start=None;phases=[]
    with path.open("rb") as f:
        for line in f:
            digest.update(line);r=json.loads(line);stage=r["stage"];counts[stage]+=1
            if stage=="start": start=r
            if stage=="terminal": term=r
            if stage=="phase_result":phases.append({"tag":r["tag"],"metrics":r["metrics"],"clock":r["clock"]})
            if stage=="panel":
                key=(r["tag"],r["key"]);assert key not in panels
                tags[key[0]]+=1
                for x in r["scoped"]:
                    if x["stage"]=="relation_cleanup":x["event_leaf"]["binding"]="normalized"
                panels[key]={k:compact(r[k]) for k in FIELDS}
    return dict(raw_sha256=digest.hexdigest(),raw_bytes=path.stat().st_size,counts=dict(counts),panel_tags=dict(tags),terminal=term,seed=start["seed"],regime=start["regime"],completed_phases=phases),panels
def main():
    p=argparse.ArgumentParser();p.add_argument("partial",type=Path);p.add_argument("reference",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    x,A=scan(a.partial);y,B=scan(a.reference)
    assert x["seed"]==y["seed"] and x["terminal"]["error"]=="bounded fresh owner"
    assert x["counts"]["ca3_write"]==x["counts"]["relation_ca3_write"]==264
    assert x["panel_tags"]["phase-4"]==46 and len(x["completed_phases"])==3
    assert len(set(A)-set(B))==0
    equal={f:sum(A[k][f]==B[k][f] for k in A) for f in FIELDS}
    assert all(equal[f]==len(A) for f in FIELDS if f!="owner_after")
    out=dict(status="INCOMPLETE_OWNER_EXACT_PREFIX_ONLY",partial=x,reference=y,matched_panels=len(A),equal=equal,execution_permitted=False)
    with a.out.open("x") as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
if __name__=="__main__":main()
