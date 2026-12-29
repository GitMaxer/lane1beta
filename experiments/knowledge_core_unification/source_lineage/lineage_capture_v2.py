"""Capture v2 exact source-lineage receipts beside, never over, legacy evidence."""
from dataclasses import asdict
import argparse
from hashlib import sha256
import csv
import inspect
import io
import json
from pathlib import Path
import platform
import sys
import os

import numpy as np
import lineage_panel as p
from lineage_certificate_v2 import split,digest,canonical,diagnostic_compare

def check(ok,reason):
    if not ok:raise ValueError(reason)
def capture_case(scenario,seed,alias,indexed):
    owner,backend,guarded,queries=p.build(scenario,seed,alias,indexed)
    before=p.snapshot(owner)
    result=[]
    raw=[]
    for q,cues in queries:
        keys=dict(seed=seed,alias=int(alias),scenario=scenario,source=q.source_id,split=q.split)
        if cues is None:
            result.append(dict(**keys,excluded=True))
            raw.append([seed,int(alias),scenario,q.source_id,q.split,"excluded","excluded","excluded",q.operation,0,"","","","","","","",""])
            continue
        dst="receiver" if q.cue.role=="giver" else "giver"
        args=p.panel.SCOPE,cues,dst
        a=backend.query(*args);b=guarded.query(*args);strict=guarded.query(*args,require_resilient=True)
        for review in (b,strict):
            check(review.answer.execution_permitted is False,"execution authority")
            if review.answer.status=="observed" or a.status!="observed":
                check(review.answer==a,"upstream answer drift")
            else:
                check(not any((review.answer.identity,review.answer.direction,review.answer.proof,
                    review.answer.geometry,review.answer.candidates)),"veto leaked fields")
        records=dict(base=split(asdict(a)),guard=split(asdict(b.answer)),strict=split(asdict(strict.answer)))
        extra=dict(guard_reason=b.reason,guard_critical_origins=list(b.critical_origins),
                   strict_reason=strict.reason,strict_critical_origins=list(strict.critical_origins))
        result.append(dict(**keys,excluded=False,answers=records,**extra))
        raw.append((q,a,b,strict))
    check(before==p.snapshot(owner),"source or anchor mutation")
    teacher=p.panel.TeacherLedger(p.panel.observed_facts())
    rows=[]
    for x in raw:
        if isinstance(x,list): rows.append(x);continue
        q,a,b,strict=x
        answer=teacher.answer(q);standard=answer.get("response");received=(a,b.answer,strict.answer)
        grades=[("correct" if r.identity==standard else "wrong") if r.status=="observed" else "withheld" for r in received]
        if q.split=="negative":
            check(all(g=="withheld" for g in grades) and a.status==answer["status"],"unsupported or changed negative")
        else:check(answer["status"]=="known","incomplete teacher")
        rows.append([seed,int(alias),scenario,q.source_id,q.split,*grades,b.reason,len(b.critical_origins),a.status,b.answer.status,strict.answer.status,standard,*(r.identity for r in received),digest(asdict(a))])
    return result,rows

def benchmark():
    p.panel.audit()
    rows=[];receipts=[]
    for scenario in p.SCENARIOS:
        for seed in p.panel.SEEDS:
            for alias in (False,True):
                a,ar=capture_case(scenario,seed,alias,False)
                b,br=capture_case(scenario,seed,alias,True)
                check(a==b and ar==br,"exact backend parity")
                receipts.extend(a);rows.extend(ar)
    check(len(receipts)==len(rows)==2592,"frozen inventory")
    # Full same-run intervention equality still matters, not a tolerance.
    by={(r["seed"],r["alias"],r["scenario"],r["source"]):r for r in receipts}
    for (seed,alias,scenario,source),r in by.items():
        control={"hidden_copy":"copy","shared_true":"clean","overlap":"clean","unbound":"clean","third":"resilient","rescued":"resilient"}.get(scenario)
        if control and not r["excluded"]:
            check(r["answers"]["base"]==by[seed,alias,control,source]["answers"]["base"],"intervention changed base")
    legacy=p.table("seed alias scenario source split base guard strict reason critical base_status guard_status strict_status expected base_id guard_id strict_id answer_sha256",rows)
    body=b"".join(canonical(r)+b"\n" for r in receipts)
    structural=[]
    for r in receipts:
        s={k:v for k,v in r.items() if k!="answers"}
        if not r["excluded"]: s["answers"]={k:v["structural"] for k,v in r["answers"].items()}
        structural.append(s)
    sb=b"".join(canonical(r)+b"\n" for r in structural)
    peer=p.HERE/"evidence"/"rows.csv"
    prior=list(csv.DictReader(io.StringIO(peer.read_text())))
    current=list(csv.DictReader(io.StringIO(legacy)))
    check(len(prior)==len(current),"legacy peer inventory")
    diffs={}
    for x,y in zip(prior,current,strict=True):
        check(x.keys()==y.keys(),"legacy schema")
        for k in x:
            if x[k]!=y[k]:diffs[k]=diffs.get(k,0)+1
    # The legacy exact failure remains an explicit separate outcome.
    check(not(set(diffs)-{"answer_sha256"}),"legacy discrete/scoring drift")
    manifest=json.loads((p.HERE/"evidence"/"summary.json").read_text())["sources"]
    owner_files=[Path(inspect.getsourcefile(x)) for x in (p.KnowledgeCore,p.IndexedKnowledge,p.WitnessFabric,p.panel,p.LineageReader,p)] + [p.HERE/"test_lineage.py",p.HERE/"verify.py"]
    observed={f.name:sha256(f.read_bytes()).hexdigest() for f in owner_files}
    check(observed==manifest,"original source pin drift")
    summary=dict(schema="lineage-capture-v2",receiver=p.RECEIVER,rows=len(receipts),nonexcluded=sum(not r["excluded"] for r in receipts),
        exact_backend_parity=True,original_source_sha256=observed,legacy_peer_sha256=sha256(peer.read_bytes()).hexdigest(),
        legacy_local_sha256=sha256(legacy.encode()).hexdigest(),legacy_peer_column_differences=diffs,
        legacy_peer_byte_equal=legacy.encode()==peer.read_bytes(),peer_raw_answers_supplied=False,
        structural_sha256=sha256(sb).hexdigest(),raw_sha256=sha256(body).hexdigest(),
        runtime=dict(python=platform.python_version(),numpy=np.__version__,machine=platform.machine(),
                     openblas_coretype=os.environ.get("OPENBLAS_CORETYPE","default"),
                     numpy_build=np.show_config(mode="dicts")),
        source_sha256={Path(inspect.getsourcefile(p)).name:sha256(Path(inspect.getsourcefile(p)).read_bytes()).hexdigest(),
                       Path(__file__).name:sha256(Path(__file__).read_bytes()).hexdigest(),
                       Path(inspect.getsourcefile(split)).name:sha256(Path(inspect.getsourcefile(split)).read_bytes()).hexdigest()})
    return summary,body,sb,legacy.encode()

def compare(left,right):
    """Separate cross-run diagnostic; no replacement for exact byte contract."""
    ls=[json.loads(line)for line in left.splitlines()];rs=[json.loads(line)for line in right.splitlines()]
    check(len(ls)==len(rs)==2592,"comparison inventory")
    result=dict(rows=len(ls),metadata_mismatch=0,structural_mismatch=0,numeric_changed=0,
                numeric_outside_bound=0,max_score_delta=0.,max_direction_delta=0.)
    for a,b in zip(ls,rs,strict=True):
        if {k:v for k,v in a.items()if k!="answers"}!={k:v for k,v in b.items()if k!="answers"}:
            result["metadata_mismatch"]+=1;continue
        if a["excluded"]:continue
        check(set(a["answers"])==set(b["answers"])=={"base","guard","strict"},"answer arms")
        for k in ("base","guard","strict"):
            c=diagnostic_compare(a["answers"][k],b["answers"][k])
            if not c["structural_equal"]:result["structural_mismatch"]+=1;continue
            if not c["numeric_exact"]:result["numeric_changed"]+=1
            if not c["within_diagnostic_bound"]:result["numeric_outside_bound"]+=1
            for field in ("max_score_delta","max_direction_delta"):result[field]=max(result[field],c[field])
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    parser.add_argument("--compare",nargs=2,type=Path)
    args=parser.parse_args()
    if args.compare:
        check(args.out is None,"compare does not write")
        print(json.dumps(compare(*(x.read_bytes()for x in args.compare)),sort_keys=True));return
    summary,body,sb,legacy=benchmark()
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
        for name,value in (("receipts.jsonl",body),("structure.jsonl",sb),("legacy_local.csv",legacy),
                           ("summary.json",json.dumps(summary,sort_keys=True,indent=2).encode()+b"\n")):
            with (args.out/name).open("xb")as f:f.write(value)
    print(json.dumps(summary,sort_keys=True))

if __name__=="__main__":main()
