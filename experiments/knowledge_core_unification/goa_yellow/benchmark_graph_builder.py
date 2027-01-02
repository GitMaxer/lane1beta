"""Fresh preregistered shape/accounting graph-construction comparison."""
import hashlib
from itertools import combinations
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

try:
    from .operators import CompatibilityGraph
    from .graph_builder import *
except ImportError:
    from operators import CompatibilityGraph
    from graph_builder import *

HERE=Path(__file__).parent
LOCK_HASH="6bdd4b4f16d73eabeea9c340fa03a53f1fd236cc219b0504bea955da391d5785"
SEEDS=(6101,6103,6107)
SIZES=(6,16,32,64,128)
FAMILIES=("sparse","dense","forbidden_heavy","functional")
METHODS=("closed_receipts","explicit_pairs","direct_masks","assembly_plus_masks")


def fixture(family,n,seed):
    salt=seed*1_000_000+n*100+FAMILIES.index(family)
    rng=random.Random(salt);prng=random.Random(salt+91_000_000_000)
    ids=[f"v{i}" for i in range(n)];prng.shuffle(ids)
    latent={key:i for i,key in enumerate(reversed(ids))}
    width=max(2,n//4);slot=lambda i:i//width;bucket=lambda i:(i%width)*3//width
    ids=tuple(ids);e=[];f=[];rs=[]
    t=time.perf_counter_ns()
    for a,b in combinations(ids,2):
        i,j=latent[a],latent[b];u=rng.random()
        if family=="functional":
            if slot(i)==slot(j):s=1 if bucket(i)==bucket(j) else 2
            elif u<.30:s=1
            elif u<.30+.7*.15:s=2
            else:s=0
        else:
            p,q={"sparse":(.05,.05),"dense":(.75,.05),"forbidden_heavy":(.05,.85)}[family]
            s=1 if u<p else 2 if u<p+q else 0
        rs.append((a,b,("unknown","same_proposition","functional_conflict")[s]))
        if s==1:e.append((a,b))
        elif s==2:f.append((a,b))
    generation=(time.perf_counter_ns()-t)/1e6
    return ids,tuple(rs),tuple(e),tuple(f),generation


def measure(ids,rs,e,f,receipt_type=None):
    n=len(ids);pairs=n*(n-1)//2;classification=n+pairs;old=3*n+4*pairs
    t=time.perf_counter_ns()
    original=CompatibilityGraph.from_edges(ids,e,f)
    old_ms=(time.perf_counter_ns()-t)/1e6
    # The original masks are already validated and immutable; mask-only
    # path is explicitly conditional on having such supplied masks.
    t=time.perf_counter_ns()
    assembly=assemble_masks_from_pair_receipts(ids,rs,budget=10**9,receipt_type=receipt_type)
    assembly_ms=(time.perf_counter_ns()-t)/1e6
    assert assembly.ok and assembly.rows==original.rows and assembly.forbidden==original.forbidden
    out=[]
    for method in METHODS:
        if method=="closed_receipts":
            call=lambda cap:build_from_pair_receipts(ids,rs,budget=cap,receipt_type=receipt_type)
        elif method=="explicit_pairs":
            call=lambda cap:build_from_explicit_pairs(ids,e,f,budget=cap)
        elif method=="direct_masks":
            call=lambda cap:build_from_masks(ids,original.rows,original.forbidden,budget=cap)
        else:
            # Full assembly + construction explicitly consumes shared cap.
            def call(cap):
                a=assemble_masks_from_pair_receipts(ids,rs,budget=cap,receipt_type=receipt_type)
                if not a.ok:return None,a.work,a.status
                b=build_from_masks(ids,a.rows,a.forbidden,budget=cap-a.work)
                return b,a.work+b.work,b.status
        t=time.perf_counter_ns();result=call(10**9);ms=(time.perf_counter_ns()-t)/1e6
        if method=="assembly_plus_masks":
            r,work,status=result
            assert status=="built" and r is not None and r.ok
            exact,used,_=call(work)
            under,used_under,st=call(work-1)
            assert exact is not None and exact.ok and used==work and st=="budget_exhausted"
            assert under is None or not under.ok
            assert used_under<=work-1
            bounded,used_old,st_old=call(old);old_fit=bounded is not None and bounded.ok
        else:
            r=result;work=r.work
            assert r.ok
            exact=call(work);under=call(work-1)
            assert exact.ok and exact.work==work and under.status=="budget_exhausted" and not under.ok
            assert under.work<=work-1
            bounded=call(old);old_fit=bounded.ok
        assert r.graph==original
        out.append([method,work,r.constructor_work,classification+work,old,
                    classification+old,int(old_fit),round(ms,5)])
    return out,round(old_ms,5),assembly.work,round(assembly_ms,5)


def actual_fixtures():
    path=os.environ.get("GOA_HKB_CORE_PATH")
    parent=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
    if not path:return []
    try:
        from .fact_compatibility import fact_graph,PairReceipt
    except (ImportError,ValueError):
        if not parent:return []
        sys.path.insert(0,parent)
        from test_pkg.fact_compatibility import fact_graph,PairReceipt
    spec=importlib.util.spec_from_file_location("goa_builder_benchmark_hkb",path)
    hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
    spec.loader.exec_module(hkb)
    entities={"p":"person","q":"person","x":"city","y":"city","r":"region","s":"region"}
    roles=(hkb.Role("born","person","city",True),hkb.Role("region","city","region",True),
           hkb.Role("likes","person","city",False))
    obs_sets=(
      ("functional",(("a","C","p","born","x","s1"),("b","C","p","born","x","s2"),
       ("c","C","p","born","y","s3"),("d","C","x","region","r","s1"),
       ("e","C","x","region","s","s2"),("f","C","p","likes","y","s1"))),
      ("typed_joins",(("a","C","p","likes","x","s1"),("b","C","p","likes","y","s1"),
       ("c","C","x","region","r","s1"),("d","C","y","region","s","s2"),
       ("e","C","q","born","x","s3"),("f","C","q","likes","y","s3"),
       ("g","C","x","region","r","s4"))),
      ("multiscope",(("a","C","p","born","x","s1"),("b","C","p","born","y","s2"),
       ("c","C","x","region","r","s1"),("d","other","p","born","x","s1"),
       ("e","other","x","region","s","s1"),("f","C","q","likes","x","s3"))))
    out=[]
    for name,obs in obs_sets:
        world=hkb.Map(entities,roles,tuple(hkb.Fact(*x) for x in obs));version=world.version
        keys=tuple(sorted(x[0] for x in obs if x[1]=="C"))
        cap=len(keys)+len(keys)*(len(keys)-1)//2
        actual=fact_graph(world,scope="C",version=version,scope_version=world.scope_versions["C"],keys=keys,budget=cap)
        rs=actual.pair_receipts
        e=tuple((r.left,r.right) for r in rs if r.relation in POSITIVE)
        f=tuple((r.left,r.right) for r in rs if r.relation=="functional_conflict")
        rows,old_ms,aw,ams=measure(actual.graph.ids,rs,e,f,PairReceipt)
        assert world.version==version
        out.append({"fixture":name,"n":len(keys),"positive":len(e),"forbidden":len(f),
                    "classification_work":actual.work,"old_constructor_ms":old_ms,
                    "assembly_work":aw,"assembly_ms":ams,"rows":rows})
    return out


def run():
    assert hashlib.sha256((HERE/"GRAPH_BUILD_PROTOCOL.md").read_bytes()).hexdigest()==LOCK_HASH
    cells=[];rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for family in FAMILIES:
                ids,rs,e,f,gen=fixture(family,n,seed)
                measured,old_ms,aw,ams=measure(ids,rs,e,f)
                cell=len(cells)
                cells.append([seed,n,family,len(e),len(f),round(gen,5),old_ms,aw,ams])
                for r in measured:rows.append([cell]+r)
    def summary(rr):
        return {"attempts":len(rr),"actual_build_work":sum(r[2] for r in rr),
                "constructor_work":sum(r[3] for r in rr),"classification_plus_build":sum(r[4] for r in rr),
                "old_shape_reserve":sum(r[5] for r in rr),"classification_plus_old":sum(r[6] for r in rr),
                "fit_old_budget":sum(r[7] for r in rr),"build_below_old":sum(r[2]<r[5] for r in rr),
                "median_ms":round(statistics.median(r[8] for r in rr),5)}
    summaries={}
    for m in METHODS:
        for f in ("ALL",)+FAMILIES:
            rr=[r for r in rows if r[1]==m and (f=="ALL" or cells[r[0]][2]==f)]
            summaries[f"{m}:{f}"]=summary(rr)
    actual=actual_fixtures()
    data={"scope":"declared graph-construction operation charge; not CPU instruction count or native energy",
          "protocol_sha256":LOCK_HASH,"summary":summaries,
          "cell_columns":["seed","n","family","positive","forbidden","fixture_generation_ms",
                          "old_validated_constructor_ms","assembly_work","assembly_ms"],
          "cells":cells,"row_columns":["cell","method","build_work","constructor_work",
                  "classification_plus_build","old_shape_reserve","classification_plus_old","fits_old_budget","ms"],
          "rows":rows,"actual_hkb_fixtures":actual}
    (HERE/"GRAPH_BUILD_BENCHMARK.json").write_text(json.dumps(data,separators=(",",":"))+"\n")
    for m in METHODS:print(m,summaries[f"{m}:ALL"])
    for a in actual:print("ACTUAL",a)


if __name__=="__main__":
    run()
