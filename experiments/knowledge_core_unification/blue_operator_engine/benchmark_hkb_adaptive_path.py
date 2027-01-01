"""Actual KnowledgeBody-backed observed-program acquisition and revision probe.

External sources are declared synthetic. Hidden generator operators are not
available to learners; all calibration/outcome Field values are read back
through actual HKB factual forward/reverse queries.
"""
from __future__ import annotations
import argparse
from collections import Counter,deque
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import itertools,json,lzma
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import require,encode,decode
from ..hkb.lattice import Field
from .hkb_adaptive_path import (
    verify_body_blob,BODY_BLOB,FACETS,ROLES,OP_NAMES,EventRef,observation_packet,
    capture_pair,capture_before,BoundBank,PathSession,OutcomeSearch,pack_field)
from .adaptive_path import Chemistry

SEEDS=(13607,13613,13619)
SCOPES=("north","south")
A_CTX=((0,0,0),(0,1,1),(1,0,1))
B_CTX=((1,1,0),(0,1,0),(1,0,0))
HELD_CTX=((0,0,1),(1,1,1))
CHEM=(Chemistry(.30,.20),Chemistry(.70,.20),Chemistry(1.,.04))
DELAY=3


def hidden_laws(rng):
    maps={}
    for op in OP_NAMES:
        dst=rng.permutation(FACETS)
        maps[op]={int(i):(int(j),tuple(map(int,rng.permutation(3))))for i,j in zip(FACETS,dst)}
    return maps


def hidden_apply(f,mapping):
    rows=[]
    for i,level,w in f.rows:
        dest,perm=mapping[i];p=[0.]*3
        for j,k in enumerate(perm):p[k]=w[j]
        rows.append((dest,level,tuple(p)))
    return Field(tuple(sorted(rows)))


def hidden_path(f,maps,path):
    for op in path:f=hidden_apply(f,maps[op])
    return f


def random_field(rng,vertices=True):
    ids=sorted(map(int,rng.choice(FACETS,6,replace=False)))
    rows=[]
    for i in ids:
        if vertices:
            pole=int(rng.integers(3));w=tuple(float(j==pole)for j in range(3))
        else:
            # Mixtures recorded as actual external measurements at trial time.
            w=tuple(map(float,rng.dirichlet(np.ones(3))))
        rows.append((i,int(rng.integers(64)),w))
    return Field(tuple(rows))


def balanced(rng,n,minimum):
    for _ in range(1024):
        rows=[random_field(rng,True)for j in range(n)]
        atoms=Counter((i,w.index(1.))for f in rows for i,level,w in f.rows)
        if all(atoms[i,k]>=minimum for i in FACETS for k in range(3)):
            # distinct structural input neighborhoods for atom learner
            if len({tuple((i,w)for i,_,w in f.rows)for f in rows})==n:return rows
    raise RuntimeError("could not generate supported external observations")


def matched_calibration(rng):
    # Strong HKB existing reference uses distinct matchings of facet pairs,
    # each pole observed on four different neighbors in FIT and a fresh one
    # in CAL. This is a declared calibration design, not an operator map.
    ids=list(map(int,rng.permutation(FACETS)))
    rows={"fit":[],"validate":[]}
    for r in range(5):
        for i,j in zip(ids[:8],ids[:7:-1],strict=True):
            for pole in range(3):
                w=tuple(float(k==pole)for k in range(3))
                v=tuple(float(k==(pole+r)%3)for k in range(3))
                rows["fit"if r<4 else"validate"].append(Field(tuple(sorted(
                    ((i,int(rng.integers(64)),w),(j,int(rng.integers(64)),v))))))
        ids=[ids[0],ids[-1],*ids[1:-1]]
    return rows


def ref(scope,context,predicate,key,partition):
    return EventRef(scope,context,1,predicate,key,key+"-src",key+"-dst",partition)


def build_body(namespace,records,predicates):
    identities=[i for r,_,_ in records for i in (r.left,r.right)]
    body=KnowledgeBody(namespace,identities,dict.fromkeys(predicates,ROLES),deep_limit=4096)
    for r,b,a in records:
        for g in ("one","two"):
            body.write(observation_packet(r,r.event+"-"+g,b,a))
    return body


def calibration(seed):
    rng=np.random.default_rng(seed+4900)
    records=[];truth={}
    for scope in SCOPES:
        maps=hidden_laws(rng);truth[scope]=maps
        for op in OP_NAMES:
            training=matched_calibration(rng)
            for part in ("fit","validate"):
                for j,b in enumerate(training[part]):
                    key=f"{scope}-cal-{op}-{part}-{j:03d}"
                    r=ref(scope,"calibration",op,key,part)
                    records.append((r,b,hidden_apply(b,maps[op])))
    body=build_body("operator-calibration-"+str(seed),records,OP_NAMES)
    pairs=[capture_pair(body,r)for r,_,_ in records]
    banks={scope:BoundBank(body,tuple(p for p in pairs if p.ref.scope==scope),(scope,"calibration",1))for scope in SCOPES}
    return body,banks,truth,records


def context_string(ctx,cap):return "path-"+"".join(map(str,ctx))+"-"+str(cap)


def trial_world(seed,truth,budget,held_per=3):
    rng=np.random.default_rng(seed+5900)
    actual=[];held=[];phases={};evalsets={};goals={}
    for scope in SCOPES:
        # Factorized full-depth law: all three context fields vary and are
        # observed; goal budget is constrained by chemistry cap.
        maps=[tuple(str(i)for i in rng.permutation(4)[:2])for j in range(3)]
        paths={c:tuple(maps[j][c[j]]for j in range(3))for c in A_CTX+B_CTX+HELD_CTX}
        def outcome(b,c,chem):return hidden_path(b,truth[scope],paths[c][:chem.depth()])
        phases[scope]=[]
        for stage,contexts in enumerate((A_CTX,B_CTX)):
            entries=[];combinations=list(itertools.product(contexts,range(3)))
            while len(entries)<budget:
                for k in rng.permutation(len(combinations)):
                    if len(entries)>=budget:break
                    c,ci=combinations[int(k)];chem=CHEM[ci]
                    b=random_field(rng,False)
                    key=f"{scope}-feedback-{stage}-{len(entries):04d}"
                    r=ref(scope,context_string(c,chem.depth()),"measurement",key,"fit")
                    actual.append((r,b,outcome(b,c,chem)));entries.append((r,chem))
                    goals[key]=paths[c][:chem.depth()]
            phases[scope].append(entries)
        evalsets[scope]={}
        for name,contexts in (("old",A_CTX),("new",B_CTX),("held",HELD_CTX)):
            entries=[]
            for c in contexts:
                for ci,chem in enumerate(CHEM):
                    for j in range(held_per):
                        b=random_field(rng,False);key=f"{scope}-test-{name}-{len(entries):04d}"
                        r=ref(scope,context_string(c,chem.depth()),"measurement",key,"validate")
                        held.append((r,b,outcome(b,c,chem)));entries.append((r,chem))
                        goals[key]=paths[c][:chem.depth()]
            evalsets[scope][name]=entries
    body=build_body("external-feedback-"+str(seed),actual,("measurement",))
    held_body=build_body("external-held-"+str(seed),held,("measurement",))
    return body,held_body,phases,evalsets,goals,actual,held


def evaluate(session,entries,held_body,goals):
    rows=[]
    before_epoch=held_body._atlas.epoch
    for ref,chem in entries:
        predicted=session.infer(ref,chem,held_body)
        # Read actual observed after only AFTER selection/inference.
        pair=capture_pair(held_body,ref)
        success=predicted.status=="inferred_candidate_only"and predicted.field==pair.after
        rows.append({"event":ref.event,"cap":chem.depth(),"status":predicted.status,
          "path":predicted.path,"goal_path_evaluation_only":goals[ref.event],"success":int(success),
          "path_exact":int(predicted.path==goals[ref.event]),"evidence_digest":predicted.evidence_digest,
          "execution_permitted":predicted.execution_permitted,"actual_pins":pair.pins})
    require(held_body._atlas.epoch==before_epoch,"inference wrote facts")
    return {"n":len(rows),"success":sum(r["success"]for r in rows),"path_exact":sum(r["path_exact"]for r in rows),
      "status":dict(Counter(r["status"]for r in rows)),"rows":rows}


def run_session(session,phases,evals,held,goals):
    ledger=[];old_before=None
    for stage,entries in enumerate(phases):
        pend=deque();rows=[]
        if isinstance(session,PathSession):
            for ref,chem in entries:
                t=session.choose(ref,chem,1)
                pend.append(t)
                if len(pend)>DELAY:
                    a=pend.popleft();reward=session.observe(a)
                    rows.append({"event":a.ref.event,"path":a.path,"reward":reward})
            while pend:
                a=pend.popleft();reward=session.observe(a)
                rows.append({"event":a.ref.event,"path":a.path,"reward":reward})
        else:
            for ref,chem in entries:
                pend.append((ref,chem))
                if len(pend)>DELAY:
                    a,b=pend.popleft();status=session.observe(a,b);rows.append({"event":a.event,"status":status})
            while pend:
                a,b=pend.popleft();status=session.observe(a,b);rows.append({"event":a.event,"status":status})
        ledger.append(rows)
        if stage==0:old_before=evaluate(session,evals["old"],held,goals)
    after=evaluate(session,evals["old"],held,goals);new=evaluate(session,evals["new"],held,goals);hh=evaluate(session,evals["held"],held,goals)
    require(old_before is not None,"missing phase")
    result={"ledger":ledger,"observed_feedback_events":sum(map(len,ledger)),"old_before":old_before,"old_after":after,
      "new":new,"held":hh,"retained":sum(a["success"]and b["success"]for a,b in zip(old_before["rows"],after["rows"])),
      "program_digest":session.digest(),"support_events":len(session.support),"pins":sum(len(p.pins)for p in session.support)}
    if isinstance(session,PathSession):
        result.update(policy=session.policy.metrics(),admissions=session.policy.admissions,actual_feedback_scalars=session.policy.feedback_count)
    else:
        result.update(candidates_tested=session.candidates,search_ms=session.ns/1e6,
          inferred_matches=dict(Counter(h["status"]for h in session.hypotheses)),hypotheses=session.hypotheses)
    return result


def revise(seed,cal,banks,sessions,feedback,held,evals,cal_records,actual_records):
    # Choose one north feedback witness that both policies actually used.
    north=sessions["north"]["incremental"]
    p=north.support[0];old_anchor=feedback._anchors[p.ref.left].digest
    south=sessions["south"]
    south_ref,chem=evals["south"]["held"][0]
    before={k:(s.digest(),s.infer(south_ref,chem,held))for k,s in south.items()}
    old_bank=banks["south"].geometry_digest;old_typed=banks["south"].typed_digest
    anchor=feedback._anchors[south["incremental"].support[0].ref.left].digest
    old_source=p.pins[0]
    change=feedback.revoke(old_source)
    north_ref,nchem=evals["north"]["held"][0]
    dep_status={k:s.infer(north_ref,nchem,held).status for k,s in sessions["north"].items()}
    require(set(dep_status.values())=={"stale_evidence"},"revoked feedback admitted stale path")
    south_after={k:(s.digest(),s.infer(south_ref,chem,held))for k,s in south.items()}
    require(south_after==before,"unrelated south program changed after feedback revoke")
    # Independent calibration source revision: alter one witnessed level,
    # leaving equal group counterpart. Re-read legal before/after authority.
    target=next(p for p in banks["north"].pairs if p.ref.predicate=="0")
    src=target.pins[0];r,b,a=next((r,b,a)for r,b,a in cal_records if r==target.ref)
    i,level,w=a.rows[0]
    alt=Field(((i,(level+1)%64,w),)+a.rows[1:])
    group=src[2]
    rev=cal.write(observation_packet(r,group,b,alt,revision=1),expected_prior=0)
    require(not banks["north"].current(),"revised calibration remained valid")
    require(banks["south"].current(),"unrelated calibrated scope lost authority")
    south_after2={k:(s.digest(),s.infer(south_ref,chem,held))for k,s in south.items()}
    require(south_after2==before and banks["south"].geometry_digest==old_bank and banks["south"].typed_digest==old_typed,
        "unrelated typed/geometric program payload changed")
    stale_rejected=False
    try:cal.revoke(src)
    except ValueError:stale_rejected=True
    require(stale_rejected,"stale prior pin was accepted")
    require(feedback._anchors[p.ref.left].digest==old_anchor and
            feedback._anchors[south["incremental"].support[0].ref.left].digest==anchor,"identity anchor changed")
    return {"feedback_revoke":change.receipt,"north_dependent_status":dep_status,"south_after_revoke_exact":True,
      "calibration_revision":rev.receipt,"north_calibration_current":False,"south_calibration_current":True,
      "north_old_pin_revoke_refused":stale_rejected,"south_program_fields_exact":True,"anchors_exact":True,
      "south_bank_digest":old_bank,"south_typed_digest":old_typed,
      "south_program_digests":{k:v[0]for k,v in before.items()}}


def source_disjoint(cal_records,actual,held):
    pools={"fit":set(),"cal":set(),"feedback":set(),"held":set()}
    ids={k:set()for k in pools}
    for records,kind in ((cal_records,"calibration"),(actual,"feedback"),(held,"held")):
        for r,b,a in records:
            k=("fit"if r.partition=="fit"else"cal")if kind=="calibration"else kind
            pools[k].update((r.event+"-one",r.event+"-two"));ids[k].update((r.left,r.right))
    for (a,b)in itertools.combinations(pools,2):
        require(not(pools[a]&pools[b])and not(ids[a]&ids[b]),"source split overlap")
    return {k:{"groups":len(v),"identities":len(ids[k])}for k,v in pools.items()}


def run(seed,budget):
    start=perf_counter();verify_body_blob()
    cal,banks,truth,cal_records=calibration(seed)
    feedback,held,phases,evals,goals,actual,held_records=trial_world(seed,truth,budget)
    disjoint=source_disjoint(cal_records,actual,held_records)
    sessions={scope:{"incremental":PathSession(banks[scope],feedback,strategy="incremental",seed=seed+11),
       "flat":PathSession(banks[scope],feedback,strategy="flat",seed=seed+13),
       "geometry_search":OutcomeSearch(banks[scope],feedback,"geometry"),
       "typed_search":OutcomeSearch(banks[scope],feedback,"typed")}for scope in SCOPES}
    results={}
    for scope in SCOPES:
        result={}
        for name,s in sessions[scope].items():
            result[name]=run_session(s,phases[scope],evals[scope],held,goals)
            print(seed,scope,name,result[name]["held"]["success"],flush=True)
        a,b=result["geometry_search"],result["typed_search"]
        # Exact set parity across every actual observed full-field search.
        require(a["hypotheses"]==b["hypotheses"],"geometry vs typed inferred candidate mismatch")
        result["search_candidate_parity"]=True
        results[scope]=result
    initial_receipts={"calibration":cal.dumps().hex(),"feedback":feedback.dumps().hex(),"held":held.dumps().hex()}
    revisions=revise(seed,cal,banks,sessions,feedback,held,evals,cal_records,actual)
    return {"seed":seed,"knowledge_body_blob":BODY_BLOB,"source_split":disjoint,
      "banks":{k:{"geometry_digest":s.geometry_digest,"typed_digest":s.typed_digest,"fit_events":sum(p.ref.partition=="fit"for p in s.pairs),
        "cal_events":sum(p.ref.partition=="validate"for p in s.pairs),"gaps":dict(s.gaps),
        "geometry_map_bytes":sum(v.nbytes for v in s.maps.values()),"typed_program_bytes":len(s.typed.packed())}for k,s in banks.items()},
      "results":results,"revision":revisions,"body_journals_before_revision_hex":initial_receipts,
      "body_journal_after_revision_sha":sha256(cal.dumps()+feedback.dumps()+held.dumps()).hexdigest(),
      "wall_seconds":perf_counter()-start}


def _refs(body):
    found={}
    for _,r in body._active.values():
        key=(r.scope,r.event)
        q=EventRef(r.scope,r.context,r.time,r.predicate,r.event,r.left,r.right,r.partition)
        require(key not in found or found[key]==q,"different active metadata variants")
        found[key]=q
    return tuple(found[k]for k in sorted(found))


def audited_rebuild(source,output):
    """Independent saved Atlas journals, matched-cache speed and revision replay."""
    data=json.loads(source.read_text())
    for d in data["seeds"]:
        j=d["body_journals_before_revision_hex"]
        cal=KnowledgeBody.loads(bytes.fromhex(j["calibration"]))
        feedback=KnowledgeBody.loads(bytes.fromhex(j["feedback"]))
        held=KnowledgeBody.loads(bytes.fromhex(j["held"]))
        pairs=[capture_pair(cal,r)for r in _refs(cal)]
        banks={scope:BoundBank(cal,tuple(p for p in pairs if p.ref.scope==scope),(scope,"calibration",1))for scope in SCOPES}
        timings={}
        for scope,bank in banks.items():
            require(bank.geometry_digest==d["banks"][scope]["geometry_digest"]and bank.typed_digest==d["banks"][scope]["typed_digest"],"rebuilt bank mismatch")
            trial=[(r,capture_pair(held,r))for r in _refs(held)if r.scope==scope]
            # Warm both exact path caches using all cap-limited libraries.
            for cap in (1,2,3):
                p=trial[cap-1][1]
                gm,_,_=bank.match_paths(p.before,p.after,cap,"geometry")
                tm,_,_=bank.match_paths(p.before,p.after,cap,"typed_compiled")
                require(gm==tm,"warm typed/cache path mismatch")
            gtimes=[];ttimes=[];gvec=[];tvec=[];cases=0;candidates=0
            bank.match_paths_vectorized(trial[0][1].before,trial[0][1].after,3,"geometry")
            bank.match_paths_vectorized(trial[0][1].before,trial[0][1].after,3,"typed")
            for q,p in trial:
                cap=int(q.context.split("-")[-1])
                # Alternate execution order to constrain cache scheduling bias.
                if cases%2:
                    t,n,tt=bank.match_paths(p.before,p.after,cap,"typed_compiled")
                    g,n2,gt=bank.match_paths(p.before,p.after,cap,"geometry")
                else:
                    g,n2,gt=bank.match_paths(p.before,p.after,cap,"geometry")
                    t,n,tt=bank.match_paths(p.before,p.after,cap,"typed_compiled")
                require(g==t and n==n2,"matched typed cache parity failed")
                if cases%2:
                    tv,n3,tvns=bank.match_paths_vectorized(p.before,p.after,cap,"typed")
                    gv,n4,gvns=bank.match_paths_vectorized(p.before,p.after,cap,"geometry")
                else:
                    gv,n4,gvns=bank.match_paths_vectorized(p.before,p.after,cap,"geometry")
                    tv,n3,tvns=bank.match_paths_vectorized(p.before,p.after,cap,"typed")
                require(g==t==gv==tv and n==n3==n4,"vectorized candidate parity failed")
                gtimes.append(gt);ttimes.append(tt);gvec.append(gvns);tvec.append(tvns);cases+=1;candidates+=n
            timings[scope]={"held_read_pairs":cases,"candidate_paths":candidates,"candidate_parity":True,
                "geometry_median_us":float(np.median(gtimes)/1000),"typed_compiled_median_us":float(np.median(ttimes)/1000),
                "geometry_search_total_ms":sum(gtimes)/1e6,"typed_compiled_search_total_ms":sum(ttimes)/1e6,
                "geometry_cache_numeric_bytes":sum(v.nbytes for v in bank.cache.values()),
                "typed_cache_numeric_bytes":sum(v.nbytes for v in bank.typed_cache.values()),
                "geometry_vectorized_total_ms":sum(gvec)/1e6,"typed_vectorized_total_ms":sum(tvec)/1e6,
                "geometry_vectorized_median_us":float(np.median(gvec)/1000),"typed_vectorized_median_us":float(np.median(tvec)/1000),
                "geometry_vector_cache_numeric_bytes":bank.vector_cache["geometry"][1].nbytes,
                "typed_vector_cache_numeric_bytes":bank.vector_cache["typed"][1].nbytes,
                "scope":"single exclusive CPU owner; actual typed outcome search, not native tick"}
        # Reconstruct revision from exact saved source and forward/reverse
        # witnessed field. Verify original receipts and post-journal SHA.
        r=d["revision"];feedback.revoke(tuple(r["feedback_revoke"]))
        new_receipt=tuple(r["calibration_revision"]);sid=new_receipt[0]
        oldpin,obs=cal._active[sid]
        ref=EventRef(obs.scope,obs.context,obs.time,obs.predicate,obs.event,obs.left,obs.right,obs.partition)
        p=capture_pair(cal,ref);i,lev,w=p.after.rows[0]
        alt=Field(((i,(lev+1)%64,w),)+p.after.rows[1:])
        packet=observation_packet(ref,oldpin.group,p.before,alt,revision=1)
        change=cal.write(packet,expected_prior=0)
        require(change.receipt==new_receipt,"revision receipt replay mismatch")
        sha=sha256(cal.dumps()+feedback.dumps()+held.dumps()).hexdigest()
        require(sha==d["body_journal_after_revision_sha"],"after-journal reconstruction SHA mismatch")
        require(not banks["north"].current()and banks["south"].current(),"rebuilt context revision guard failed")
        d["matched_cache_audit"]=timings
        d["revision"]["calibration_revision_packet_hex"]=packet.hex()
        d["revision"]["journal_reconstruction_verified"]=True
        d["revision"]["after_journal_digests"]={k:sha256(b.dumps()).hexdigest()for k,b in [("calibration",cal),("feedback",feedback),("held",held)]}
        print(d["seed"],"audited rebuild and matched cache",flush=True)
    tmp=output.with_suffix(".tmp");tmp.write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n");tmp.replace(output)





def canonical_json(x):
    return (json.dumps(x,allow_nan=False,separators=(",",":"))+"\n").encode()

def pack_receipts(source,manifest_path):
    payload=json.loads(source.read_text())
    meta={k:v for k,v in payload.items()if k!="seeds"}; files=[]
    for row in payload["seeds"]:
        raw=canonical_json(row); packed=lzma.compress(raw,preset=6)
        name=f"hkb_adaptive_path_evidence_{row['seed']}.json.xz"
        dest=manifest_path.with_name(name); dest.write_bytes(packed)
        require(lzma.decompress(dest.read_bytes())==raw,"pack reconstruction mismatch")
        files.append(dict(seed=row["seed"],file=name,compressed_bytes=len(packed),
                          compressed_sha256=sha256(packed).hexdigest(),
                          raw_bytes=len(raw),raw_sha256=sha256(raw).hexdigest()))
    manifest=dict(format="seedwise-json-xz-v1",metadata=meta,files=files,
                  logical_sha256=sha256(canonical_json(payload)).hexdigest())
    manifest_path.write_bytes(canonical_json(manifest))
    require(rebuild_receipts(manifest_path,None)==payload,"manifest reconstruction mismatch")

def rebuild_receipts(manifest_path,output):
    m=json.loads(manifest_path.read_text()); rows=[]
    for f in m["files"]:
        packed=manifest_path.with_name(f["file"]).read_bytes()
        require(len(packed)==f["compressed_bytes"] and sha256(packed).hexdigest()==f["compressed_sha256"],"compressed receipt mismatch")
        raw=lzma.decompress(packed)
        require(len(raw)==f["raw_bytes"] and sha256(raw).hexdigest()==f["raw_sha256"],"raw receipt mismatch")
        row=json.loads(raw);require(row["seed"]==f["seed"],"seed mismatch");rows.append(row)
    payload={**m["metadata"],"seeds":rows}; raw=canonical_json(payload)
    require(sha256(raw).hexdigest()==m["logical_sha256"],"logical receipt mismatch")
    if output is not None:output.write_bytes(raw)
    return payload


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    p.add_argument("--budget",type=int,default=160)
    p.add_argument("--output",type=Path,default=Path(__file__).with_name("hkb_adaptive_path_evidence.json"))
    p.add_argument("--audit-source",type=Path)
    p.add_argument("--pack-source",type=Path)
    p.add_argument("--rebuild-manifest",type=Path)
    a=p.parse_args();rows=[]
    if a.pack_source:
        pack_receipts(a.pack_source,a.output);return
    if a.rebuild_manifest:
        rebuild_receipts(a.rebuild_manifest,a.output);return
    if a.audit_source:
        audited_rebuild(a.audit_source,a.output);return
    for seed in a.seeds:
        rows.append(run(seed,a.budget))
        out={"method":"actual KnowledgeBody typed Atlas pair/revision path inference; declared synthetic sources, no native ticks",
             "budget_per_phase":a.budget,"seeds":rows}
        tmp=a.output.with_suffix(".tmp");tmp.write_text(json.dumps(out,allow_nan=False,separators=(",",":"))+"\n");tmp.replace(a.output)
        print(seed,"complete",flush=True)
if __name__=="__main__":main()
