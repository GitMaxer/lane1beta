"""Recompute G11 source/read geometry plus full-vocabulary confidence from verified native receipts."""
import argparse,base64,hashlib,json,math,struct
from collections import Counter
from pathlib import Path
import numpy as np
from capacity import require,geometry,full_scores,calibrate,EOS

PIN="4b3c39f0d51390fadbec9e7b0521d6777ab43c61"
BASE="experiments/knowledge_core_unification/blue_g11/"
ARMS=("stock","key_only","source_cue","common_cue_sham")
SEEDS=(4013,4019,4027)
RAW_SHA={
4013:"4cb1e33ed41aadd8de60d481f996e5f0b992cfddc28feb974877a9bddfdbad98",
4019:"1c662c13c7d0508c88ee6309fe25db5f9a35bb23e763f9bad44471112e2062a6",
4027:"6f85755d0c5aca63cc9a916a4305bbaba18c4db79259545b7a8c85395e868fca",
}
BLOCKS={"read_afferent":(0,64),"read_history":(64,128),"read_binding":(128,384),
        "read_population":(384,512),"read_rates":(512,516)}
DIMS={"raw_query":64,"ca3_pole":64,"presented":64,"read":516,**{x:b-a for x,(a,b) in BLOCKS.items()}}
def sha(b):return hashlib.sha256(b).hexdigest()
def one(items,msg):
    require(len(items)==1,msg);return items[0]
def first(items,msg):
    require(bool(items),msg);return items[0]
def tensor(r,n):
    b=base64.b64decode(r["b64"],validate=True)
    require(r["dtype"]=="float32" and r["shape"]==[n] and len(b)==n*4 and sha(b)==r["sha256"],"tensor hash/shape")
    a=np.frombuffer(b,dtype="<f4")
    require(np.isfinite(a).all(),"tensor nonfinite")
    return a,b

def feature_hash(b,n):
    s=str(("torch.float32",(n,))).encode("ascii")+b'\0'+hashlib.sha256(b).digest()
    return sha(b"ziwago.trainer-handoff.data.v1\0"+b"t"+struct.pack(">Q",len(s))+s)

def score(r):
    require(r["full_vocabulary_count"]==50257,"vocabulary count")
    b=base64.b64decode(r["score_f32_b64"],validate=True)
    require(sha(b)==r["score_f32_sha256"] and len(b)==50257*4,"score hash/shape")
    x=np.frombuffer(b,dtype="<f4")
    require(np.isfinite(x).all(),"nonfinite score")
    if r["eventful"]:require(int(np.argmax(x))==r["winner"],"score argmax")
    return x

def verify_path(p,target):
    """Check all actual rank/ledger rows; no fabricated EOS from no physical event."""
    a=p["actual"];rr=p["ranks"];raw=a["raw_decisions"];obs=p["receipts"]
    require(rr and len(rr)==len(raw)==len(obs)==a["decision_count"],"receipt count")
    prefix=[]; silent=0
    for i,(r,z,o) in enumerate(zip(rr,raw,obs)):
        require(i==r["position"]==z["position"]==o["position"] and prefix==r["prefix"]==o["prefix"],"native prefix")
        require(r["eventful"] is z["eventful"] is o["eventful"] and r["full_vocabulary_count"]==z["vocabulary"]==o["vocabulary"]==50257,"availability/vocab")
        scores=score(r)
        if r["eventful"]:
            w=r["winner"];require(w==z["selected"]==z["argmax"]==o["argmax"] and z["raw_eos"]["available"] is True,"winner join")
            prefix.append(w)
            if w==EOS:require(i==len(rr)-1,"post EOS decision")
        else:
            require(i==len(rr)-1 and z["status"]=="no_mesh_event" and z["selected"] is None and not z["raw_eos"]["available"] and not o["raw_eos"]["available"],"eventless completion")
            require(r.get("top2_margin") is None and r["margin"] is None and r["rank"] is None,"invented score on missing event")
            silent+=1
    closed=bool(prefix and prefix[-1]==EOS)
    exact=closed and prefix==[target,EOS]
    require(prefix==a["decision_ids"] and a["eventless_decisions"]==silent and a["learned_eos"] is closed and a["immediate_eos"] is (prefix==[EOS]),"decision summary")
    require(p["exact"] is exact and a["completed_correct"] is exact,"exact content+EOS")
    if closed:require(a["finish_reason"]=="learned_eos" and not silent,"EOS reason")
    if silent:require(a["finish_reason"]=="no_mesh_event" and not closed,"unavailable reason")
    return exact

def parse_panel(p,c):
    target=c["response_ids"][0]
    require(c["response_ids"]==[target] and p["expected"]==[target,EOS] and target!=EOS,"one-token label contract")
    require(c["split"]==p["split"] and c["variant"] in (0,2),"native held split")
    h=one([z for z in p["geometry"] if z["stage"]=="hmce_begin"],"source witness")
    require(h["source"]==p["key"] and h["raw_sha"]==sha(c["prompt"].encode()) and h["prompt_ids"]==c["prompt_ids"],"literal source join")
    exact=verify_path(p,target)
    rank=p["ranks"][0];require(rank["prefix"]==[] and rank["position"]==0 and rank["target"]==target,"first target audit join")
    q=first([z for z in p["events"] if z["stage"]=="raw_query"],"raw query witness")
    ca=first([z for z in p["events"] if z["stage"]=="ca3_cleanup"],"cleanup witness")
    # Earliest ingress/CA3 observations are not conditional on final event.
    vectors={"raw_query":tensor(q["vector"],64)[0],"ca3_pole":tensor(ca["pole"],64)[0]}
    if rank["eventful"]:
        # Unique selected first read with exact native feature bytes, not any reconstructed read.
        candidates=[]
        for z in p["events"]:
            if z["stage"]=="decoder_component" and z["pos"]==0:
                a,b=tensor(z["read"],516)
                if feature_hash(b,516)==rank["feature_sha256"]:candidates.append((z,a))
        z,read=one(candidates,"exact first decoder read")
        require(z["prefix"]==[],"read prefix")
        vectors.update(presented=tensor(z["presented"],64)[0],read=read)
        vectors.update({x:read[a:b] for x,(a,b) in BLOCKS.items()})
        s=full_scores(score(rank),target,rank["winner"])
        require(math.isclose(s["top2_margin"],rank["top2_margin"],abs_tol=2e-6,rel_tol=0),"global margin mismatch")
    else:
        vectors.update({x:None for x in DIMS if x not in vectors});s=None
    # This is visible literal color, not hidden role identity or novel knowledge.
    return {"source":h["raw_sha"],"conjunction":"literal_color:"+c["word"],"color":c["word"],
            "key":p["key"],"variant":c["variant"],"split":c["split"],"target":target,
            "eventful":rank["eventful"],"winner":rank.get("winner"),"exact":exact,"score":s,
            "vectors":vectors}

def parse_seed(raw,manifest,seed):
    require(seed in RAW_SHA,"unrecognized seed")
    body=Path(raw).read_bytes();m=json.loads(Path(manifest).read_text())
    require(len(body)==m["raw_bytes"] and sha(body)==m["raw_sha256"]==RAW_SHA[seed] and body.endswith(b'\n'),"pinned raw bytes")
    start=None;end=None;pan=[];lines=0
    for l in body.splitlines():
        r=json.loads(l);lines+=1
        if lines==1:start=r
        if r["stage"]=="panel" and r.get("tag")=="post":pan.append(r)
        end=r
    require(lines==m["raw_lines"] and start["stage"]=="start" and start["seed"]==m["seed"]==seed and start["runtime"]==m["source_runtime"] and tuple(start["arms"])==ARMS,"manifest/start pin")
    require(end["stage"]=="terminal" and end["status"]=="COMPLETE" and end["same_owner"],"owner restoration")
    cases={c["key"]:c for c in start["cases"]}
    require(len(cases)==len(start["cases"])==12,"case inventory")
    expected={f"A-{i}-{v}" for i in range(4) for v in (0,2)}
    require({c["word"] for c in cases.values()}=={"tan","red","blue","pink"},"literal classes")
    require(len(pan)==32 and set(p["arm"] for p in pan)==set(ARMS),"post inventory")
    panels={p["arm"]:[a for a in pan if a["arm"]==p["arm"]] for p in pan}
    result=[]
    records={}
    for arm,ps in panels.items():
        require(len(ps)==8 and {p["key"] for p in ps}==expected,"post case inventory")
        require(len({(p["owner_after"],p["W_after"],p["sidecar_after"]) for p in ps})==1,"mixed physical state")
        rows=[parse_panel(p,cases[p["key"]]) for p in sorted(ps,key=lambda p:p["key"])]
        for row in rows:row["owner"]=str(seed)
        owner=ps[0]["owner_after"];group=f"{seed}:{owner}:{arm}"
        metrics={name:geometry([{"source":r["source"],"group":group+":"+name,"label":r["conjunction"],"vector":r["vectors"][name]} for r in rows],dim) for name,dim in DIMS.items()}
        result.append(dict(seed=seed,arm=arm,physical_owner=owner,metrics=metrics))
        records[arm]=[{k:v for k,v in row.items() if k!="vectors"} for row in rows]
    return result,records

def run(root):
    geo=[];rows={a:[] for a in ARMS}
    for seed in SEEDS:
        g,r=parse_seed(root/f"{seed}.raw.jsonl",root/f"{seed}.manifest.json",seed)
        geo.extend(g)
        for a,v in r.items():rows[a].extend(v)
    # Frozen before scoring: dev 4013/4019 × tan/red; held 4027 × blue/pink.
    # All variants of those conjunctions are kept together. Discard mixed cells.
    cal={a:calibrate(v,("4013","4019"),("literal_color:tan","literal_color:red"),("4027",),("literal_color:blue","literal_color:pink")) for a,v in rows.items()}
    return {"scope":"archive post native literal-color family; not hidden role/conjunction acquisition or new native execution",
            "source_commit":PIN,"raw_sha":RAW_SHA,"read_block_layout":"coincidence_sll.py pinned 64+64+256+128+4","geometry":geo,
            "calibration":cal,"observed_first_records":rows,"release_permitted":False}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("raw_dir",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(run(a.raw_dir),indent=2,sort_keys=True,allow_nan=False)+"\n")
