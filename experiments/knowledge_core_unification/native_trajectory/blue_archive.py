"""Read-only pinned Blue03J physical trajectory extraction.

Receipts are from actual archived native execution. Pin compressed + raw
bytes; inspect source proof and physical frames. No new native execution,
no logits/teacher/output IDs/response labels read into the learning API.
"""
import base64
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from trajectory import Episode, TICKS, MAX_D, require, digest

PINS={
"static":("10ff8c22b492b6ac1bf9cf4ad4e80ef79cf2b61f6dbab160e32be8909d5dc21f",
          "43ceae23c019380fae670696502a06c866971edef074e5f935e663c246751934",
          "7a46b3f51bf4114de28c0a368ae252ec426f404f6736775d2ba07af2560d05b8"),
"position":("f614062d484c767d805b620e99970c9d76deb98628f7f5019ddd9be133963360",
            "62323bca6a72ba7e5b0ea528a1af8f03500b4bcb95c9425cc7b0bd73f893c191",
            "91a163935c5fb9ae90738c0d128ba9da3ed0e977b073a6b38b7756c5cfe26c15")
}
ANCHOR="635abb7dd4600f6a68f4931eb1bb7e3ead78062fe1e7d6edec827fa49e7f26ec"
RUNTIME="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"
MAX_RAW=450*1024**2
MAX_LINE=32*1024**2
CHANNEL="mesh"
PATHS={("stamped","filed","sealed"),("filed","sealed","stamped")}

def sha(x):return hashlib.sha256(x).hexdigest()

def tensor(rec):
    require(type(rec) is dict and set(rec)=={"shape","dtype","sha256","b64"},"missing actual tensor")
    dims=rec["shape"]
    require(type(dims) is list and len(dims)<=6 and all(type(i) is int and 0<i<=MAX_D for i in dims),"tensor shape")
    size=math.prod(dims)
    require(1<=size<=MAX_D and rec["dtype"] in ("float32","float64","float16","int64","int32","int16","int8","uint8","bool"),"tensor dtype/cap")
    dtype=np.dtype(rec["dtype"]).newbyteorder("<")
    require(type(rec["b64"]) is str and len(rec["b64"])<=4*((size*dtype.itemsize+2)//3),"tensor base64 cap")
    raw=base64.b64decode(rec["b64"],validate=True)
    require(len(raw)==size*dtype.itemsize and sha(raw)==rec["sha256"],"tensor SHA/size")
    z=np.frombuffer(raw,dtype=dtype).astype(np.float64)
    require(np.isfinite(z).all() and np.max(np.abs(z))<=1e6,"tensor finite/cap")
    return z,tuple(dims)

def _span(raw,s):
    a,b=s["start"],s["end"]
    require(type(a) is int and type(b) is int and 0<=a<b<=len(raw)
            and type(s["literal"]) is str and raw[a:b]==s["literal"].encode("utf-8"),"exact source byte span")
    return a,b

def _subsequence(ids,span,after=0):
    require(type(span) is list and span and all(type(t) is int and 0<=t<50257 for t in span),"BPE span")
    for start in range(after,len(ids)-len(span)+1):
        if ids[start:start+len(span)]==span:return start+len(span)
    raise ValueError("recorded BPE span not in order")

def extract(panel,case,declaration,path,mode,owner,clock,archive_pin):
    """Strict extractor for a single source-specific, closed native trace."""
    require(panel["stage"]=="panel" and panel["tag"]=="post-A" and panel["mode"]==mode
            and panel["owner_after"]==owner and case["key"]==declaration["source_id"]==path["source_id"]==panel["key"],"panel ownership")
    require(case["split"]==declaration["split"]==panel["split"] and case["split"] in ("train","heldout")
            and declaration["status"]=="witnessed" and case["template"]==declaration["template"]
            and case["template"] in (0,1,2) and (case["split"]=="heldout")== (case["template"]==2),"source partition")
    role=case["source_role"]
    require(role==panel["role"]==declaration["requested_role"] and role in ("giver","receiver"),"source role")
    require(case["prompt"]==declaration["prompt"] and type(case["prompt"]) is str,"source bytes")
    raw=case["prompt"].encode("utf-8"); doc=sha(raw)
    require(len(raw)<=4096 and doc==declaration["raw_sha256"],"raw source digest")
    occ=declaration["occurrences"]; steps=path["steps"]
    require(len(occ)==2 and {o["role"] for o in occ}=={"giver","receiver"} and len(steps)==3,"source inventory")
    spans=[_span(raw,o) for o in occ+steps]
    require(all(b<=c for (_,b),(c,_) in zip(sorted(spans),sorted(spans)[1:])),"overlapping literal occurrences")
    group=tuple(sorted(o["literal"] for o in occ))
    action=tuple(s["literal"] for s in steps)
    require(action in PATHS and [s["role"] for s in steps]==["step-0","step-1","step-2"]
            and all(a["end"]<=b["start"] for a,b in zip(steps,steps[1:]))
            and type(path["scope"]) is str and path["scope"].endswith("|route:"+"/".join(action)),"ordered source path")
    ids=case["prompt_ids"]
    require(type(ids) is list and 0<len(ids)<=256 and all(type(t) is int and 0<=t<50257 and t!=50256 for t in ids),"observed prompt IDs")
    scoped=panel["scoped"]
    require(type(scoped) is list and len(scoped)<=512,"scope cap")
    chosen=[e for e in scoped if e["stage"]=="scoped_selected_row" and e.get("authority") is True]
    apical=[e for e in scoped if e["stage"]=="scoped_apical" and e.get("trace_status")=="unique" and e.get("row") is not None]
    require(chosen and apical and len({e["row"] for e in chosen+apical})==1
            and all(e["source"]==case["key"] and type(e["row"]) is int and e["row"]>=0 for e in chosen+apical),"native selected row/unique trace")
    geometry=[e for e in scoped if e["stage"]=="scoped_cleanup" and e.get("geometry") is not None]
    require(geometry,"no witnessed geometry")
    g_pins=[]
    for e in geometry:
        g=e["geometry"]
        require(e["source"]==case["key"] and g["binding"]==mode and g["role"]==role
                and g["path_scope"]==path["scope"] and g["source_ids"]==ids
                and set(g["step_ids"])=={"step-0","step-1","step-2"}
                and set(g["span_ids"])=={"giver","receiver"},"wrong source/BPE receipt")
        at=0
        for s in steps:at=_subsequence(ids,g["step_ids"][s["role"]],at)
        for o in occ:_subsequence(ids,g["span_ids"][o["role"]])
        require(type(g["operator_sha"]) is str and len(g["operator_sha"])==64 and all(c in "0123456789abcdef" for c in g["operator_sha"]),"geometry pin")
        g_pins.append(g["operator_sha"])
    require(len(set(g_pins))==1,"conflicting source relation transform")
    # First five frames in every source panel, independent of EOS or correct output.
    events=panel["events"]
    require(type(events) is list and len(events)<=512,"native event cap")
    phys=[e for e in events if e["stage"]=="physical"]
    require(len(phys)==panel["actual"]["physical_ticks"] and len(phys)>=TICKS
            and [e["tick"] for e in phys]==list(range(clock+1,clock+len(phys)+1))
            and all(e["before"]==e["tick"]-1 for e in phys),"physical tick/frame continuity")
    vec=[];shape=[];hashes=[]
    for e in phys[:TICKS]:
        z,s=tensor(e[CHANNEL]);vec.append(z);shape.append(s);hashes.append(e[CHANNEL]["sha256"])
    require(len(set(shape))==1,"changing physical state shape")
    pin=digest([archive_pin,owner,case["key"],doc,declaration["revision"],role,action,ids,
                path["scope"],g_pins[0],chosen[0]["row"],[e["tick"] for e in phys[:TICKS]],hashes])
    return Episode("Blue03J:"+mode+":"+owner,doc,pin,group,role,action,case["template"],
                   tuple(e["tick"] for e in phys[:TICKS]),np.stack(vec)),shape[0]

def load(root,mode):
    require(mode in PINS,"archive mode")
    path=Path(root)/"results"/(mode+".jsonl.gz")
    compressed,raw_pin,owner=PINS[mode]
    with path.open("rb") as f:require(hashlib.file_digest(f,"sha256").hexdigest()==compressed,"compressed archive SHA")
    h=hashlib.sha256(); size=0; start=anchor=terminal=None; cases={};decls={};paths={};episodes=[]
    shape=None; seen=set(); negative=set()
    with gzip.open(path,"rb") as f:
        while True:
            line=f.readline(MAX_LINE+1)
            if not line:break
            size+=len(line);require(len(line)<=MAX_LINE and size<=MAX_RAW,"bounded archive")
            h.update(line); row=json.loads(line)
            require(terminal is None,"data after terminal")
            stage=row["stage"]
            if start is None:
                require(stage=="start" and row["mode"]==mode and row["seed"]==3097 and row["source"]==RUNTIME,"native cohort")
                start=row; cases={c["key"]:c for c in row["cases"]}
                decls={d["source_id"]:d for d in row["source_declaration"]}
                paths={p["source_id"]:p for p in row["path_declaration"]}
                require(len(cases)==len(decls)==51 and len(paths)==50,"source declaration count")
            elif stage=="initial_anchor":
                require(anchor is None and row["sha256"]==ANCHOR and row["body"]["owner"]==start["owner"]
                        and digest(row["body"])==ANCHOR,"exact paired initial anchor")
                anchor=row["sha256"]
            elif stage=="panel":
                key=(row["tag"],row["key"])
                require(key not in seen,"duplicate native panel")
                seen.add(key)
                if row["tag"]=="post-A":
                    ep,s=extract(row,cases[row["key"]],decls[row["key"]],paths[row["key"]],mode,owner,960,compressed)
                    require(shape is None or s==shape,"mixed native mesh shape")
                    shape=s;episodes.append(ep)
                elif row["tag"] in ("negative","step-revoked"):
                    require(not any(e["stage"]=="scoped_selected_row" and e.get("authority") is True for e in row["scoped"])
                            and not any(e["stage"]=="scoped_apical" and e.get("row") is not None for e in row["scoped"]),"negative source authority")
                    negative.add(key)
            elif stage=="terminal":
                require(row["status"]=="COMPLETE" and row["mode"]==mode and row["seed"]==3097
                        and row["clock"]==960 and row["final_owner"]==owner and row["release_permitted"] is False
                        and row["B_started"] is False,"terminal owner/clock")
                terminal=row
    require(h.hexdigest()==raw_pin and anchor==ANCHOR and terminal is not None,"raw archive/closure integrity")
    require(len(episodes)==48 and len({e.document for e in episodes})==48
            and all(sum(e.template==i for e in episodes)==16 for i in range(3))
            and len({e.group for e in episodes})==2 and all(sum(e.group==g and e.template==i for e in episodes)==8
                for g in {e.group for e in episodes} for i in range(3))
            and len(negative)==4,"complete native inventory")
    return tuple(sorted(episodes,key=lambda e:(e.template,e.group,e.document))),{
        "mode":mode,"compressed_sha256":compressed,"raw_sha256":raw_pin,"initial_anchor":anchor,
        "final_owner":owner,"mesh_shape":shape,"episodes":len(episodes),"physical_pairs":len(episodes)*(TICKS-1),
        "excluded_negatives":len(negative),"first_five_all_cases":True}
