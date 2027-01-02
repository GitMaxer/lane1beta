"""Fresh preregistered exact charged constructor policy comparison."""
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
    from .transpose_graph import (build_transpose_from_pair_receipts,build_transpose_from_explicit_pairs,
                                  build_transpose_from_masks,transpose_constructor_schedule)
    from .constructor_selector import *
except ImportError:
    from operators import CompatibilityGraph
    from graph_builder import build_from_pair_receipts,build_from_explicit_pairs,build_from_masks
    from transpose_graph import (build_transpose_from_pair_receipts,build_transpose_from_explicit_pairs,
                                 build_transpose_from_masks,transpose_constructor_schedule)
    from constructor_selector import *

HERE=Path(__file__).parent
LOCK_HASH="28fd65023230659bdfa2d66beb5ea5f5251e18d28fac8224bddb5fc4ce1cd1e5"
SEEDS=(8101,8103,8107)
SIZES=(6,16,30,64,100,128,255,512)
FAMILIES=("sparse","dense","forbidden_heavy","functional","threshold_below","threshold_above")
METHODS=("closed_receipts","explicit_pairs","direct_masks")


def fixture(family,n,seed):
    salt=seed*1_000_000+n*100+FAMILIES.index(family)
    rng=random.Random(salt);prng=random.Random(salt+91_000_000_000)
    ids=[f"v{i}" for i in range(n)];latent={key:i for i,key in enumerate(ids)}
    prng.shuffle(ids);ids=tuple(ids)
    width=max(2,n//4);slot=lambda i:i//width;bucket=lambda i:(i%width)*3//width
    m=n*(n-1)//2
    designated=None;cross=None
    if family.startswith("threshold"):
        base,V=constructor_choices(n,0)
        step=constructor_choices(n,2)[0]-base
        cross=max(0,(V-base)//step+1)
        target=min(m,max(0,cross-(1 if family=="threshold_below" else 0)))
        designated=set(rng.sample(range(m),target))
    rs=[];e=[];f=[]
    for idx,(a,b) in enumerate(combinations(ids,2)):
        i,j=latent[a],latent[b];u=rng.random()
        if designated is not None:
            s=(1 if u<.5 else 2) if idx in designated else 0
        elif family=="functional":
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
    return ids,tuple(rs),tuple(e),tuple(f),cross


def measure(ids,rs,e,f,receipt_type=None):
    original=CompatibilityGraph.from_edges(ids,e,f)
    n=len(ids);classification=n+n*(n-1)//2
    out=[]
    for method in METHODS:
        if method=="closed_receipts":
            old=lambda b:build_from_pair_receipts(ids,rs,budget=b,receipt_type=receipt_type)
            new=lambda b:build_transpose_from_pair_receipts(ids,rs,budget=b,receipt_type=receipt_type)
            select=lambda b:build_selected_from_pair_receipts(ids,rs,budget=b,receipt_type=receipt_type)
        elif method=="explicit_pairs":
            old=lambda b:build_from_explicit_pairs(ids,e,f,budget=b)
            new=lambda b:build_transpose_from_explicit_pairs(ids,e,f,budget=b)
            select=lambda b:build_selected_from_explicit_pairs(ids,e,f,budget=b)
        else:
            old=lambda b:build_from_masks(ids,original.rows,original.forbidden,budget=b)
            new=lambda b:build_transpose_from_masks(ids,original.rows,original.forbidden,budget=b)
            select=lambda b:build_selected_from_masks(ids,original.rows,original.forbidden,budget=b)
        results=[]
        timings=[]
        for call in (old,new,select):
            t=time.perf_counter_ns();r=call(10**9);ms=(time.perf_counter_ns()-t)/1e6
            assert r.ok and (r.graph.ids,r.graph.rows,r.graph.forbidden)==(original.ids,original.rows,original.forbidden)
            exact=call(r.work)
            assert exact.ok and exact.work==r.work
            under=call(r.work-1)
            assert under.status=="budget_exhausted" and not under.ok and under.graph is None
            results.append(r);timings.append(round(ms,5))
        o,t,r=results
        ingestion=o.work-o.constructor_work
        assert ingestion==t.work-t.constructor_work
        O=o.constructor_work;V=t.constructor_work-transpose_constructor_schedule(n).schedule_scalar
        offline=ingestion+SELECTOR_FEE+min(O,V)
        assert r.work==offline and r.work<=min(o.work,t.work)+SELECTOR_FEE
        assert r.selected_constructor==("original" if O<=V else "transpose")
        out.append([method,o.work,t.work,r.work,offline,ingestion,O,V,r.selector_work,
                    r.selected_constructor,classification+o.work,classification+t.work,
                    classification+r.work,*timings])
    return out


def invalid_panel():
    out=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        for n in (6,16,64,128,255,512):
            ids=tuple(f"v{i}" for i in range(n));full=(1<<n)-1
            for dense in (False,True):
                if dense:
                    rows=[full^(1<<i) for i in range(n)]
                    # Remove exactly one direction of two distinct pairs.
                    rows[0]&=~2;rows[2]&=~8
                else:
                    rows=[0]*n
                    # Two asymmetric edges, even count. Random disjoint
                    # vertices to keep exact route shape but varied masks.
                    a,b,c,d=rng.sample(range(n),4)
                    rows[a]|=1<<b;rows[c]|=1<<d
                rows=tuple(rows);forbid=(0,)*n
                old=build_from_masks(ids,rows,forbid,budget=10**9)
                new=build_transpose_from_masks(ids,rows,forbid,budget=10**9)
                r=build_selected_from_masks(ids,rows,forbid,budget=10**9)
                assert all(x.status=="refused" and x.graph is None for x in (old,new,r))
                under=build_selected_from_masks(ids,rows,forbid,budget=r.work-1)
                assert under.status=="budget_exhausted" and under.graph is None
                out.append([seed,n,int(dense),r.selected_constructor,r.work,under.work])
    assert {r[3] for r in out}=={"original","transpose"}
    return out


def actual_fixtures():
    path=os.environ.get("GOA_HKB_CORE_PATH");parent=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
    if not path:return []
    try:
        from .fact_compatibility import fact_graph,PairReceipt
        from .test_constructor_selector import actual_worlds
    except (ImportError,ValueError):
        if not parent:return []
        sys.path.insert(0,parent)
        from test_pkg.fact_compatibility import fact_graph,PairReceipt
        from test_constructor_selector import actual_worlds
    spec=importlib.util.spec_from_file_location("goa_selector_benchmark_hkb",path)
    hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
    spec.loader.exec_module(hkb)
    out=[]
    for name,world in actual_worlds(hkb):
        version=world.version
        keys=tuple(sorted(f.key for f in world.facts if f.scope=="C"))
        cap=len(keys)+len(keys)*(len(keys)-1)//2
        actual=fact_graph(world,scope="C",version=version,scope_version=world.scope_versions["C"],keys=keys,budget=cap)
        rs=actual.pair_receipts
        e=tuple((r.left,r.right) for r in rs if r.relation in ("same_proposition","coobserved_typed_join","coobserved_subject"))
        f=tuple((r.left,r.right) for r in rs if r.relation=="functional_conflict")
        rows=measure(actual.graph.ids,rs,e,f,PairReceipt)
        assert world.version==version
        out.append({"name":name,"n":len(keys),"positive":len(e),"forbidden":len(f),
                    "classification":actual.work,"rows":rows})
    return out


def run():
    assert hashlib.sha256((HERE/"SELECTOR_PROTOCOL.md").read_bytes()).hexdigest()==LOCK_HASH
    cells=[];rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for family in FAMILIES:
                ids,rs,e,f,cross=fixture(family,n,seed)
                measured=measure(ids,rs,e,f)
                cell=len(cells)
                cells.append([seed,n,family,len(e),len(f),cross,transpose_constructor_schedule(n).padded_size])
                for r in measured:rows.append([cell]+r)
    def summary(rr):
        old=sum(r[2] for r in rr);trans=sum(r[3] for r in rr);new=sum(r[4] for r in rr)
        return {"attempts":len(rr),"old_work":old,"transpose_work":trans,"selected_work":new,
                "strongest_fixed":"original" if old<=trans else "transpose",
                "offline_charged":sum(r[5] for r in rr),
                "offline_gap":sum(r[4]-r[5] for r in rr),
                "selector_fee_sum":sum(r[9] for r in rr),
                "original_selected":sum(r[10]=="original" for r in rr),
                "transpose_selected":sum(r[10]=="transpose" for r in rr),
                "better_old":sum(r[4]<r[2] for r in rr),"better_transpose":sum(r[4]<r[3] for r in rr),
                "over_best_fixed_max":max(r[4]-min(r[2],r[3]) for r in rr),
                "old_classification_plus":sum(r[11] for r in rr),
                "transpose_classification_plus":sum(r[12] for r in rr),
                "selected_classification_plus":sum(r[13] for r in rr),
                "old_median_ms":round(statistics.median(r[14] for r in rr),5),
                "transpose_median_ms":round(statistics.median(r[15] for r in rr),5),
                "selected_median_ms":round(statistics.median(r[16] for r in rr),5)}
    summaries={}
    for method in METHODS:
        for family in ("ALL",)+FAMILIES:
            for n in (0,)+SIZES:
                rr=[r for r in rows if r[1]==method and (family=="ALL" or cells[r[0]][2]==family)
                    and (n==0 or cells[r[0]][1]==n)]
                summaries[f"{method}:{family}:{n or 'ALL'}"]=summary(rr)
    invalid=invalid_panel();actual=actual_fixtures()
    data={"scope":"declared construction accounting, not CPU instruction count or native energy",
          "protocol_sha256":LOCK_HASH,"selector_fee":SELECTOR_FEE,"summary":summaries,
          "cell_columns":["seed","n","family","positive","forbidden","theoretical_crossover_occupied_pairs","padded_size"],
          "cells":cells,"row_columns":["cell","method","old_work","transpose_work","selected_work",
             "offline_charged","common_ingestion","original_validation","transpose_validation","selector_fee",
             "route","old_classification_plus","transpose_classification_plus","selected_classification_plus",
             "old_ms","transpose_ms","selected_ms"],"rows":rows,
          "invalid_columns":["seed","n","dense","route","rejected_work","cutoff_work"],
          "invalid_rows":invalid,"actual_hkb_fixtures":actual}
    (HERE/"SELECTOR_BENCHMARK.json").write_text(json.dumps(data,separators=(",",":"))+"\n")
    for m in METHODS:
        print(m,summaries[f"{m}:ALL:ALL"])
    print("invalid",len(invalid))
    print("actual",actual)


if __name__=="__main__":
    run()
