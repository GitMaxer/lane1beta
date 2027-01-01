"""Role-conditioned P52 input geometry from pinned original compact native receipts.

No common-owner causal comparison; explicit lack of source authority. Score
summaries are not full score bytes, so no confidence fitting from these receipts.
"""
import argparse,gzip,json
from pathlib import Path
from collections import Counter
import numpy as np
from audit_g11 import sha,tensor,one
from capacity import require,geometry,EOS

SHA={"repeat":"f9be4b6ffcbad5cf7945ab0fd60325753da3abac87c505c80c41619771d1c05d",
"context":"612016232f4cbc3c1c3fd12cc2273ffbc3e4def29cede9ebbce94acb201e4e74",
"sham":"edd99757b93e7aa292d3f13804386449c2ff586bd1d169b2c6eb1e417ac8f093"}
FIELDS=("native_mesh","transported_mesh","actual_transmitted","context_residual","actual_presented")

def pair_stats(rows,field):
    # Compare labels across each role independently; role inventory not an autonomous parser.
    out={}
    for role in ("giver","receiver","all_role_target"):
        subset=[r for r in rows if role=="all_role_target" or r["role"]==role]
        def label(r):return f"{r['role']}:{r['target']}" if role=="all_role_target" else str(r['target'])
        out[role]=geometry([{"source":r["key"],"group":r["owner"]+":"+field+":"+role,"label":label(r),"vector":r["vectors"][field]} for r in subset],64)
    return out

def audit(path,arm):
    require(arm in SHA,"arm")
    b=gzip.decompress(Path(path).read_bytes())
    require(sha(b)==SHA[arm],"pinned P52 receipt bytes")
    d=json.loads(b)
    require(d["seed"]==2963 and d["route"]=="context" and d["mode"]==arm and d["variant"]=="train_only_source_trajectory" and d["release"] is False,"P52 pin")
    rows=d["panels"]["A6"]
    require(len(rows)==16 and len({r["key"] for r in rows})==16 and len({r["owner"] for r in rows})==1,"A6 inventory/owner")
    require(Counter(r["role"] for r in rows)==Counter(giver=8,receiver=8),"role counts")
    out=[];availability=Counter()
    for r in sorted(rows,key=lambda a:a["key"]):
        q=one([z for z in r["scoped"] if z["stage"]=="relation_token_transport" and z["pos"]==0],"transport")
        y=one([z for z in r["scoped"] if z["stage"]=="relation_token_result" and z["pos"]==0],"physical input result")
        rank=r["ranks"][0]; ledger=r["actual"]["raw_decisions"][0]
        require(q["source"]==y["source"]==r["key"] and q["prefix"]==y["prefix"]==rank["prefix"]==[],"source/prefix")
        require(q["target_input"] is False and y["target_input"] is False and q["source_proposal"] is True and q["applied"] is True,"transport evidence")
        require(q["clock_before"]==y["clock_before"] and y["clock_after"]-y["clock_before"]==len(y["physical_frame_ticks"]) and y["physical_frame_ticks"]==list(range(y["clock_before"]+1,y["clock_after"]+1)),"physical ticks")
        require(y["eventful"] is rank["eventful"] is ledger["eventful"] and y["score_count"]==rank["full_vocabulary_count"]==ledger["vocabulary"]==50257 and rank["score_f32_sha256"]==y["score_f32_sha256"],"first score metadata")
        require(type(rank["target"]) is int and 0<=rank["target"]<EOS,"known target posthoc")
        if rank["eventful"]:
            require(rank["winner"]==y["raw_winner"]==ledger["selected"]==ledger["argmax"],"first decision")
        else: require(ledger["selected"] is None and not r["exact"],"eventless not exact")
        v={}
        for f in FIELDS:
            value,b0=tensor(y[f] if f=="actual_presented" else q[f],64);v[f]=value
        a=r["actual"];exact=a["decision_ids"]==[rank["target"],EOS] and a["learned_eos"]
        require(r["exact"] is bool(exact) and a["completed_correct"] is bool(exact),"exact endpoint")
        availability["eventful"]+=int(rank["eventful"]);availability["source_authority"]+=int(q["source_authority"]);availability["exact"]+=int(exact)
        out.append({"key":r["key"],"role":r["role"],"target":rank["target"],"owner":r["owner"],"vectors":v})
    return {"arm":arm,"seed":d["seed"],"physical_owner":rows[0]["owner"],"raw_sha":SHA[arm],
            "scope":"observed native physical input even when first decision eventless; no inference authority or new learning",
            "availability":dict(availability),"geometry":{f:pair_stats(out,f) for f in FIELDS},
            "full_score_bytes_available":False,"calibration":"UNASSESSED_SINGLE_SEED_AND_SCORE_BYTES_MISSING",
            "release_permitted":False}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw_dir",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=[audit(a.raw_dir/(x+".json.gz"),x) for x in SHA]
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+"\n")
