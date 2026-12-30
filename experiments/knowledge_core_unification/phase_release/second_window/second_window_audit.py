"""Read-only Frontier-0339 retrospective falsifier; no native owner and no actuator.
Pinned genuine 0338 public raw receipts. Eligibility never reads expected or target
scores; evaluation uses expected only after a fixed pair is classified. A matched
aggregate frame list/recovery count is not a per-window physical intervention proof.
"""
from pathlib import Path
import collections, gzip, hashlib, json, math, sys

EOS=50256
PINS={
"phase-3701-field":"a41067656cdd41e375907cd0a1112d6d548f8f86f322bfa4ce0b01d8c9de40f1",
"phase-3709-field":"e393da4a533954176f068ebfe3910229dffed3e3d65716f7d19efd4d21ea7770",
"phase-3719-field":"976895e83f152c81c790aa22ca40fea92c4ba6b20ca61c3cab17fdf3280cc6a4",
"crossover-3701-forward":"24d89bc45904334dbcaa9a9f777985d67e4fcbcddd3c4931ff4547cc5b221dca",
"crossover-3701-inverse":"0e40652203e67f70ffae526ee03a8b8c04890c7b2295f1ba0dfeccea54785329",
"crossover-3709-inverse":"cdd8a6af99c9b52792ec1cec22fb62d7de5900a8d2495fd8e8b2798b4ef8b9fc",
"crossover-3709-repair":"4699ff74d746465c7aaaf9c837dd7997fda33deac1e7b2ff39bb6bd8723d0f7b",
"crossover-3719-forward":"dfbc0ad24eae9c13b9818056597f590a6b4c13f58222f0a1216a513d9b55209e",
"crossover-3719-repair":"3fca1b3893f91106cc1b650cee204dfbf55ff3291767b2a7f7965e62c777e293",
}
FIRST_KEYS=("pos","prefix","event","winner","feature","frames","recovery","delivered","encoded","mixture")
SOURCE_KEYS=("prompt","sources","ca3","upstream")
def require(flag, reason):
    if not flag: raise ValueError(reason)
def sha(s): return hashlib.sha256(s).hexdigest()
def digest(s):
    return isinstance(s,str) and len(s)==64 and all(c in "0123456789abcdef" for c in s)
def finite(v): return type(v) in (float,int) and math.isfinite(v)
def valid_id(v): return type(v)==int and 0<=v<=EOS
def native_path(row):
    """Validate actual native chronology, winner-only identity and event availability.
    This is archived receipt consistency, not live authenticity or cryptography."""
    require(isinstance(row.get("paths"),list) and row["paths"],"missing paths")
    require(isinstance(row.get("ids"),list) and all(valid_id(x) for x in row["ids"]),"invalid output")
    ids=[]; end=None
    for i,p in enumerate(row["paths"]):
        require(type(p.get("event"))==bool and type(p.get("pos"))==int and p["pos"]==i and isinstance(p.get("prefix"),list) and all(valid_id(x) for x in p["prefix"]) and p.get("prefix")==ids,"chronology/prefix")
        frames=p.get("frames")
        require(isinstance(frames,list) and frames and all(type(t)==int and t>=0 for t in frames) and frames==list(range(frames[0],frames[0]+len(frames))),"bad frames")
        require(end is None or frames[0]==end+1,"cross-decision frames")
        end=frames[-1]
        require(type(p.get("recovery"))==int and p["recovery"]>=0 and digest(p.get("feature")),"bad physical receipt")
        require(digest(p.get("delivered")) and ("encoded" not in p or digest(p["encoded"])),"bad transport receipt")
        if p["event"]:
            require(valid_id(p.get("winner")) and finite(p.get("eos")) and type(p.get("eos_rank"))==int and 1<=p["eos_rank"]<=EOS+1,"event without winner/score")
            require((p["winner"]==EOS)==(p["eos_rank"]==1),"EOS winner/rank mismatch")
            ids.append(p["winner"])
            require(p["winner"]!=EOS or i==len(row["paths"])-1,"advance past EOS")
        else:
            require(i==len(row["paths"])-1 and p.get("winner") is None and p.get("score") is None and p.get("eos") is None and p.get("eos_rank") is None,"eventless decision fabricated")
    require(ids==row["ids"],"committed IDs mismatch")
    finish=row.get("finish")
    require(finish in ("no_mesh_event","learned_eos","token_budget"),"unknown finish")
    require((finish=="no_mesh_event")== (not row["paths"][-1]["event"]) and (finish=="learned_eos")== (bool(ids) and ids[-1]==EOS),"finish mismatch")
    return row

def qualified_sources(row):
    sources=row.get("sources")
    return isinstance(sources,list) and bool(sources) and all(isinstance(s,dict) and s.get("status")=="QUALIFIED" and s.get("trace")=="unique" and digest(s.get("source")) and digest(s.get("direction")) for s in sources)

def match_second(left,right,left_owner,right_owner):
    """Outcome-blind scope/aggregate budget match. No expected IDs or score targets."""
    native_path(left);native_path(right)
    if not(digest(left_owner) and left_owner==right_owner and left.get("key")==right.get("key")):return "owner_or_case"
    if not(qualified_sources(left) and qualified_sources(right) and isinstance(left.get("prompt"),str) and digest(left.get("upstream")) and isinstance(left.get("ca3"),list) and all(left.get(k)==right.get(k) for k in SOURCE_KEYS)):return "source"
    if min(len(left["paths"]),len(right["paths"]))<2:return "second_missing"
    a,b=left["paths"][0],right["paths"][0]
    if not(a["event"] and b["event"] and all(a.get(k)==b.get(k) for k in FIRST_KEYS)):return "first_physical"
    a,b=left["paths"][1],right["paths"][1]
    if not(a["prefix"]==b["prefix"] and a["frames"]==b["frames"] and a["recovery"]==b["recovery"]):return "aggregate_budget"
    return "matched_aggregate_only"

def evaluate(row):
    """Retrospective evaluator, never used to decide which rows are matched."""
    native_path(row)
    expected=row["expected"]; ids=row["ids"]; paths=row["paths"]
    require(isinstance(expected,list) and expected and all(valid_id(x) for x in expected) and expected[-1]==EOS,"bad evaluator target")
    require(EOS not in expected[:-1],"premature evaluator target")
    correct=ids==expected and row["finish"]=="learned_eos"
    p=paths[1] if len(paths)>1 else None
    if p is None:second="not_observed"
    elif not p["event"]:second="no_event"
    elif p["prefix"]!=expected[:1] or len(expected)<2:second="wrong_first_or_no_target"
    elif p["winner"]==expected[1]:second="correct_eventful"
    elif p["winner"]==EOS:second="early_eos"
    else:second="wrong_eventful_content"
    return {"exact":correct,"second":second,"wanted_second":"STOP" if len(expected)>1 and expected[1]==EOS else "CONTINUE" if len(expected)>1 else "NONE",
            "ids":ids,"finish":row["finish"],"ticks":row["ticks"],"second_eos_margin":None if p is None else p.get("eos"),
            "second_target_eos":None if p is None or p.get("score") is None else p["score"].get("target_eos")}

def load_archive(root,name):
    f=root/name/"raw.jsonl.gz"
    if not f.exists():f=root/(name+".jsonl.gz")
    if not f.exists():f=root/(name.split("-",1)[1]+".jsonl.gz")
    data=f.read_bytes();require(sha(data)==PINS[name],"raw SHA mismatch")
    rows=[json.loads(line) for line in gzip.decompress(data).splitlines()]
    require(rows[0]["stage"]=="start" and rows[-1]["stage"]=="end" and rows[-1]["restored"] is True and rows[-1]["installed"] is False,"archive boundary")
    require(rows[0]["source"]["runtime_source_sha256"]=="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71" and rows[0]["vocab"]==EOS+1,"source/vocab")
    owners={};speech={}
    for row in rows:
        if row["stage"]=="block":
            require(row["block"] not in owners and row["restored"] is True and digest(row["owner"]),"block restore")
            owners[row["block"]]=row["owner"]
        elif row["stage"]=="speech":
            native_path(row)
            key=(row["block"],row["key"]);require(key not in speech,"duplicate case");speech[key]=row
    for mode in ("live","clock"):
        require(mode in owners and owners[mode]==rows[-1]["owner"],"end owner mismatch")
    return owners,speech

def run(root):
    results=[];cohorts={}; controls=collections.Counter(); allpairs=collections.Counter()
    for name in PINS:
        owners,speech=load_archive(root,name)
        modes=("clock","hold","sham","attenuate","global","external") if name.startswith("phase") else ("clock","hold","sham")
        counts=collections.Counter()
        for (mode,key),row in speech.items():
            if mode!="live":continue
            ev=evaluate(row);counts[ev["second"]]+=1;counts["total"]+=1;counts["exact"]+=ev["exact"]
            other=speech[("clock",key)]
            counts["clock_equal"]+=all(row.get(k)==other.get(k) for k in SOURCE_KEYS+("ids","finish","ticks")) and len(row["paths"])==len(other["paths"]) and all(all(a.get(k)==b.get(k) for k in ("event","winner","feature","frames","recovery","encoded","prefix")) for a,b in zip(row["paths"],other["paths"]))
            for alt in modes:
                observed=speech[(alt,key)]
                matched=match_second(row,observed,owners[mode],owners[alt])
                eo=evaluate(observed)
                allpairs[(name.split("-")[0],alt,matched,ev["second"],eo["second"],"exact" if ev["exact"] else "not_exact","exact" if eo["exact"] else "not_exact")]+=1
            if ev["second"] not in ("no_event","early_eos"):continue
            record={"archive":name,"key":key,"owner":owners["live"],"live":ev,
                    "live_first_feature":row["paths"][0]["feature"],"live_second_feature":row["paths"][1]["feature"],
                    "live_second_encoded":row["paths"][1].get("encoded"),"live_second_frames":row["paths"][1]["frames"],
                    "live_second_recovery":row["paths"][1]["recovery"],"live_second_gain":row["paths"][1].get("gain"),"alternatives":{}}
            for alt in modes:
                other=speech[(alt,key)]
                status=match_second(row,other,owners[mode],owners[alt])
                ee=evaluate(other);p=other["paths"][1] if len(other["paths"])>1 else None
                record["alternatives"][alt]={"match":status,"eval":ee,"second_encoded":None if p is None else p.get("encoded"),"second_feature":None if p is None else p["feature"],"frames":None if p is None else p["frames"],"recovery":None if p is None else p["recovery"]}
                controls[(name.split("-")[0],ev["second"],alt,status,ee["second"],"exact" if ee["exact"] else "not_exact")]+=1
            results.append(record)
        cohorts[name]=dict(counts)
    return {"scope":"retrospective actual 0338; source-qualified aggregate second-decision matches only, no counterfactual or per-window proof; no native learning","gzip_sha256":PINS,"cohorts":cohorts,"comparisons":[[list(k),v] for k,v in sorted(controls.items())],"all_pair_matrix":[[list(k),v] for k,v in sorted(allpairs.items())],"failure_rows":results}
if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True, indent=2))
