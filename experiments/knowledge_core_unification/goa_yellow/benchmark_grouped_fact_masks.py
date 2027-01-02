"""Fresh actual-Map grouped compatibility scaling vs root full pair oracle."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

try:
    from .grouped_fact_masks import grouped_fact_graph,verify_group_certificate,explain_grouped_pair
    from .constructor_selector import build_selected_from_explicit_pairs
    from .fact_compatibility import classify_fact_pairs
except ImportError:
    from grouped_fact_masks import grouped_fact_graph,verify_group_certificate,explain_grouped_pair
    from constructor_selector import build_selected_from_explicit_pairs
    parent=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
    if parent:sys.path.insert(0,parent)
    from test_pkg.fact_compatibility import classify_fact_pairs

HERE=Path(__file__).parent
LOCK_HASH="ee63898b5a44e8d6fb43ef7d16f26d6755d6ca34adb6c17505ba4df2a1df588f"
SEEDS=(9101,9103,9107)
SIZES=(8,16,32,64,128,256,512)
FAMILIES=("sparse","dense","forbidden_heavy","typed_chain","mixed")


def load_hkb():
    path=os.environ["GOA_HKB_CORE_PATH"]
    spec=importlib.util.spec_from_file_location("goa_grouped_benchmark_hkb",path)
    hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
    spec.loader.exec_module(hkb)
    return hkb,hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture(hkb,family,n,seed):
    rng=random.Random(seed*1_000_000+n*100+FAMILIES.index(family))
    entities={**{f"a{i}":"A" for i in range(n+2)},**{f"b{i}":"B" for i in range(n+2)}}
    roles=(hkb.Role("aa","A","A",False),hkb.Role("af","A","A",True),
           hkb.Role("ab","A","B",True),hkb.Role("ba","B","A",False))
    obs=[]
    for i in range(n):
        if family=="sparse":s,role,o,src=f"a{i}","aa",f"a{i+1}",f"source{i}"
        elif family=="dense":s,role,o,src="a0","aa",f"a{i+1}","shared"
        elif family=="forbidden_heavy":s,role,o,src="a0","af",f"a{i+1}",f"src{i%4}"
        elif family=="typed_chain":
            if i>=1 and i%7==0:
                prev=obs[-1];s,role,o,src=prev.subject,prev.role,prev.obj,prev.source
            elif i%2==0:
                s,role,o,src=f"a{i//2}","ab",f"b{i//2}",f"chain{i//8}"
            else:
                s,role,o,src=f"b{i//2}","ba",f"a{i//2+1}",f"chain{i//8}"
        else:
            if i>=1 and rng.random()<.14:
                prev=rng.choice(obs);s,role,o,src=prev.subject,prev.role,prev.obj,prev.source
            else:
                r=rng.choice(roles);role=r.name
                width=max(2,n//16)
                s=f"{r.domain.lower()}{rng.randrange(width)}"
                o=f"{r.target.lower()}{rng.randrange(width)}"
                src=f"s{rng.randrange(4)}"
        obs.append(hkb.Fact(f"r{i:04d}","C",s,role,o,src))
    # Other context remains in current HKB but not in selected local graph.
    foreign=hkb.Fact("foreign","other","a0","af","a1","outside")
    world=hkb.Map(entities,roles,tuple(obs)+(foreign,))
    keys=[x.key for x in obs];rng.shuffle(keys)
    return world,tuple(keys)


def measure(world,keys):
    version=world.version;sv=world.scope_versions["C"];n=len(keys)
    kwargs=dict(owner="owner",generation=version,scope="C",scope_version=sv)
    t=time.perf_counter_ns()
    old=classify_fact_pairs(world,scope="C",version=version,scope_version=sv,keys=keys,
                            budget=n+n*(n-1)//2)
    old_class_ms=(time.perf_counter_ns()-t)/1e6
    assert old.complete
    t=time.perf_counter_ns()
    ob=build_selected_from_explicit_pairs(old.ids,old.compatible,old.forbidden,budget=10**9)
    old_build_ms=(time.perf_counter_ns()-t)/1e6
    assert ob.ok
    t=time.perf_counter_ns()
    new=grouped_fact_graph(world,keys=keys,budget=10**9,**kwargs)
    new_ms=(time.perf_counter_ns()-t)/1e6
    assert new.ok
    assert (new.graph.ids,new.graph.rows,new.graph.forbidden)==(ob.graph.ids,ob.graph.rows,ob.graph.forbidden)
    t=time.perf_counter_ns()
    audit=verify_group_certificate(world,new,owner="owner",budget=10**9)
    audit_ms=(time.perf_counter_ns()-t)/1e6
    assert audit.ok
    # Compare independently known relation statuses for all represented
    # relation kinds on each fixture; no pair-receipt inventory in new graph.
    sample={}
    for p in old.pair_receipts:sample.setdefault(p.relation,p)
    explanation_work=0
    for p in sample.values():
        x=explain_grouped_pair(world,new,p.left,p.right,owner="owner",budget=10**9)
        assert x.status=="explained" and x.relation==p.relation
        explanation_work+=x.work
    exact=grouped_fact_graph(world,keys=keys,budget=new.work,**kwargs)
    under=grouped_fact_graph(world,keys=keys,budget=new.work-1,**kwargs)
    assert exact.ok and exact.work==new.work and exact.graph.rows==new.graph.rows
    assert under.status=="budget_exhausted" and not under.ok and under.graph is None
    exact_audit=verify_group_certificate(world,new,owner="owner",budget=audit.work)
    under_audit=verify_group_certificate(world,new,owner="owner",budget=audit.work-1)
    assert exact_audit.ok and exact_audit.work==audit.work and under_audit.status=="budget_exhausted"
    assert world.version==version
    cert=new.certificate
    masks=list(cert.propositions)+list(cert.functional_slots)+list(cert.source_subjects)+[
                        m for pair in cert.typed_joins for m in pair]
    return [old.work,ob.work,old.work+ob.work,new.group_work,new.build_receipt.work,new.work,
            audit.work,new.work+audit.work,len(old.pair_receipts),len(masks),
            sum((mask.bit_length()+7)//8 for mask in masks),
            len(old.compatible),len(old.forbidden),len(old.pair_receipts)-len(old.compatible)-len(old.forbidden),
            len(sample),explanation_work,ob.selected_constructor,new.build_receipt.selected_constructor,
            round(old_class_ms,5),round(old_build_ms,5),round(new_ms,5),round(audit_ms,5)]


def run():
    assert hashlib.sha256((HERE/"GROUPED_FACT_PROTOCOL.md").read_bytes()).hexdigest()==LOCK_HASH
    hkb,core_sha=load_hkb()
    rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for family in FAMILIES:
                world,keys=fixture(hkb,family,n,seed)
                measured=measure(world,keys)
                rows.append([seed,n,family]+measured)
    def summary(rr):
        return {"attempts":len(rr),"old_pair_work":sum(r[3] for r in rr),
                "old_explicit_build":sum(r[4] for r in rr),"old_total":sum(r[5] for r in rr),
                "grouped_mask_work":sum(r[6] for r in rr),"grouped_mask_build":sum(r[7] for r in rr),
                "grouped_total":sum(r[8] for r in rr),"independent_group_audit":sum(r[9] for r in rr),
                "grouped_plus_audit":sum(r[10] for r in rr),
                "pair_receipt_count":sum(r[11] for r in rr),"group_mask_count":sum(r[12] for r in rr),
                "raw_group_mask_payload_bytes":sum(r[13] for r in rr),
                "positive":sum(r[14] for r in rr),"forbidden":sum(r[15] for r in rr),"unknown":sum(r[16] for r in rr),
                "explained_relation_samples":sum(r[17] for r in rr),
                "grouped_below_old":sum(r[8]<r[5] for r in rr),
                "grouped_plus_audit_below_old":sum(r[10]<r[5] for r in rr),
                "median_old_ms":round(statistics.median(r[21]+r[22] for r in rr),5),
                "median_grouped_ms":round(statistics.median(r[23] for r in rr),5),
                "median_group_audit_ms":round(statistics.median(r[24] for r in rr),5)}
    summaries={}
    for family in ("ALL",)+FAMILIES:
        for n in (0,)+SIZES:
            rr=[r for r in rows if (family=="ALL" or r[2]==family) and (n==0 or r[1]==n)]
            summaries[f"{family}:{n or 'ALL'}"]=summary(rr)
    d={"scope":"actual pinned typed HKB Map authored fixtures; declared work, not native ATP or truth completeness",
       "protocol_sha256":LOCK_HASH,"hkb_core_sha256":core_sha,"summary":summaries,
       "row_columns":["seed","n","family","old_pair_work","old_explicit_build","old_total",
          "grouped_mask_work","grouped_mask_build","grouped_total","independent_group_audit","grouped_plus_audit",
          "pair_receipt_count","group_mask_count","raw_group_mask_payload_bytes","positive","forbidden","unknown",
          "explained_relation_samples","explanation_work","old_constructor","new_constructor",
          "old_classification_ms","old_build_ms","grouped_total_ms","group_audit_ms"],"rows":rows}
    (HERE/"GROUPED_FACT_BENCHMARK.json").write_text(json.dumps(d,separators=(",",":"))+"\n")
    for f in ("ALL",)+FAMILIES:print(f,summaries[f"{f}:ALL"])


if __name__=="__main__":
    run()
