"""Fresh preregistered transpose-constructor comparison, same ingestion."""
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
    from .graph_builder import build_from_pair_receipts,build_from_explicit_pairs,build_from_masks
    from .transpose_graph import *
except ImportError:
    from operators import CompatibilityGraph
    from graph_builder import build_from_pair_receipts,build_from_explicit_pairs,build_from_masks
    from transpose_graph import *

HERE=Path(__file__).parent
LOCK_HASH="c255cdb9c36f4475c2422a483192b14f61ca732d329e36fb72d1c083dbc5124a"
SEEDS=(7101,7103,7107)
SIZES=(6,16,30,64,100,128,255,512)
FAMILIES=("sparse","dense","forbidden_heavy","functional")
METHODS=("closed_receipts","explicit_pairs","direct_masks")


def fixture(family,n,seed):
    salt=seed*1_000_000+n*100+FAMILIES.index(family)
    rng=random.Random(salt);prng=random.Random(salt+91_000_000_000)
    ids=[f"v{i}" for i in range(n)];latent={key:i for i,key in enumerate(ids)}
    prng.shuffle(ids);ids=tuple(ids)
    width=max(2,n//4);slot=lambda i:i//width;bucket=lambda i:(i%width)*3//width
    rs=[];e=[];f=[]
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
    return ids,tuple(rs),tuple(e),tuple(f)


def measure(ids,rs,e,f,receipt_type=None):
    original=CompatibilityGraph.from_edges(ids,e,f)
    n=len(ids);classification=n+n*(n-1)//2;old_shape=3*n+4*n*(n-1)//2
    schedule=transpose_constructor_schedule(n)
    out=[]
    for method in METHODS:
        if method=="closed_receipts":
            old=lambda b:build_from_pair_receipts(ids,rs,budget=b,receipt_type=receipt_type)
            new=lambda b:build_transpose_from_pair_receipts(ids,rs,budget=b,receipt_type=receipt_type)
        elif method=="explicit_pairs":
            old=lambda b:build_from_explicit_pairs(ids,e,f,budget=b)
            new=lambda b:build_transpose_from_explicit_pairs(ids,e,f,budget=b)
        else:
            # Supplied immutable masks conditional; no avoided assembly claim.
            old=lambda b:build_from_masks(ids,original.rows,original.forbidden,budget=b)
            new=lambda b:build_transpose_from_masks(ids,original.rows,original.forbidden,budget=b)
        for implementation,call in (("original",old),("transpose",new)):
            t=time.perf_counter_ns();r=call(10**9);ms=(time.perf_counter_ns()-t)/1e6
            assert r.ok and (r.graph.ids,r.graph.rows,r.graph.forbidden)==(original.ids,original.rows,original.forbidden)
            if implementation=="transpose":
                assert r.constructor_work==schedule.total and type(r.graph) is TransposeCompatibilityGraph
            else:
                assert type(r.graph) is CompatibilityGraph
            exact=call(r.work)
            assert exact.ok and exact.work==r.work
            under=call(r.work-1)
            assert under.status=="budget_exhausted" and not under.ok and under.graph is None
            out.append([method,implementation,r.work,r.constructor_work,classification+r.work,
                        old_shape,round(ms,5)])
    return out,schedule


def actual_fixture():
    path=os.environ.get("GOA_HKB_CORE_PATH");parent=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
    if not path:return None
    try:
        from .fact_compatibility import fact_graph,PairReceipt
    except (ImportError,ValueError):
        if not parent:return None
        sys.path.insert(0,parent)
        from test_pkg.fact_compatibility import fact_graph,PairReceipt
    spec=importlib.util.spec_from_file_location("goa_transpose_benchmark_hkb",path)
    hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
    spec.loader.exec_module(hkb)
    entities={"p":"person","x":"city","y":"city","r":"region"}
    roles=(hkb.Role("born","person","city",True),hkb.Role("region","city","region",True))
    facts=tuple(hkb.Fact(k,sco,s,rel,o,src) for k,sco,s,rel,o,src in (
          ("a","C","p","born","x","s1"),("b","C","p","born","x","s2"),
          ("c","C","p","born","y","s3"),("d","C","x","region","r","s1"),
          ("e","C","y","region","r","s3"),("f","C","x","region","r","s4"),
          ("g","other","p","born","x","s5")))
    world=hkb.Map(entities,roles,facts);version=world.version
    actual=fact_graph(world,scope="C",version=version,scope_version=world.scope_versions["C"],
                      keys=[f.key for f in facts if f.scope=="C"],budget=21)
    rs=actual.pair_receipts
    e=tuple((r.left,r.right) for r in rs if r.relation in ("same_proposition","coobserved_typed_join","coobserved_subject"))
    f=tuple((r.left,r.right) for r in rs if r.relation=="functional_conflict")
    out,schedule=measure(actual.graph.ids,rs,e,f,PairReceipt)
    assert world.version==version
    return {"n":actual.graph.size,"positive":len(e),"forbidden":len(f),
            "classification_work":actual.work,"padded_size":schedule.padded_size,"rows":out}


def run():
    assert hashlib.sha256((HERE/"TRANSPOSE_PROTOCOL.md").read_bytes()).hexdigest()==LOCK_HASH
    cells=[];rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for family in FAMILIES:
                ids,rs,e,f=fixture(family,n,seed)
                measured,schedule=measure(ids,rs,e,f)
                cell=len(cells)
                cells.append([seed,n,family,len(e),len(f),schedule.padded_size,schedule.row_words,
                              schedule.padded_words,schedule.total])
                for r in measured:rows.append([cell]+r)
    by={(r[0],r[1],r[2]):r for r in rows}
    summary={}
    for method in METHODS:
        for family in ("ALL",)+FAMILIES:
            for n in (0,)+SIZES:
                rr=[r for r in rows if r[1]==method and r[2]=="transpose"
                    and (family=="ALL" or cells[r[0]][2]==family) and (n==0 or cells[r[0]][1]==n)]
                bb=[by[r[0],r[1],"original"] for r in rr]
                a=sum(r[3] for r in rr);b=sum(r[3] for r in bb)
                summary[f"{method}:{family}:{n or 'ALL'}"]={
                    "attempts":len(rr),"old_build_work":b,"new_build_work":a,
                    "old_constructor_work":sum(r[4] for r in bb),"new_constructor_work":sum(r[4] for r in rr),
                    "old_classification_plus_build":sum(r[5] for r in bb),
                    "new_classification_plus_build":sum(r[5] for r in rr),
                    "new_below_old":sum(r[3]<q[3] for r,q in zip(rr,bb)),
                    "equal":sum(r[3]==q[3] for r,q in zip(rr,bb)),
                    "old_median_ms":round(statistics.median(r[7] for r in bb),5),
                    "new_median_ms":round(statistics.median(r[7] for r in rr),5)}
    actual=actual_fixture()
    data={"scope":"declared graph construction units; not hardware instructions/ATP",
          "protocol_sha256":LOCK_HASH,"summary":summary,
          "cell_columns":["seed","n","family","positive","forbidden","padded_size","row_words","padded_words","transpose_constructor_schedule"],
          "cells":cells,"row_columns":["cell","method","implementation","build_work","constructor_work",
                    "classification_plus_build","old_shape_context","ms"],"rows":rows,
          "actual_hkb_fixture":actual}
    (HERE/"TRANSPOSE_BENCHMARK.json").write_text(json.dumps(data,separators=(",",":"))+"\n")
    for m in METHODS:
        print(m,summary[f"{m}:ALL:ALL"])
        for f in FAMILIES:print(f,summary[f"{m}:{f}:ALL"])
    print("ACTUAL",actual)


if __name__=="__main__":
    run()
