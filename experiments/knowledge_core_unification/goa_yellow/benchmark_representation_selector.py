"""Fresh actual-Map conservative representation selection comparison."""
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
    from .grouped_fact_masks import grouped_fact_graph,verify_group_certificate
    from .constructor_selector import build_selected_from_explicit_pairs
    from .representation_selector import select_fact_representation
    from .fact_compatibility import classify_fact_pairs
except ImportError:
    from grouped_fact_masks import grouped_fact_graph,verify_group_certificate
    from constructor_selector import build_selected_from_explicit_pairs
    from representation_selector import select_fact_representation
    parent=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
    if parent:sys.path.insert(0,parent)
    from test_pkg.fact_compatibility import classify_fact_pairs

HERE=Path(__file__).parent
LOCK_HASH="cf99cae37b178f05e5b1e1dfa4b770163cfbedb0a8a864431f570baf9fbdadd6"
SEEDS=(10101,10103,10107)
SIZES=(8,16,32,64,128,256,512)
FAMILIES=("sparse","dense","forbidden_heavy","typed_chain","mixed","intermediate","overlap")


def load_hkb():
    path=os.environ["GOA_HKB_CORE_PATH"]
    spec=importlib.util.spec_from_file_location("goa_repr_benchmark_hkb",path)
    hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
    spec.loader.exec_module(hkb)
    return hkb,hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture(hkb,family,n,seed):
    rng=random.Random(seed*1_000_000+n*100+FAMILIES.index(family))
    entities={**{f"a{i}":"A" for i in range(n+2)},**{f"b{i}":"B" for i in range(n+2)}}
    roles=(hkb.Role("aa","A","A",False),hkb.Role("af","A","A",True),
           hkb.Role("ab","A","B",True),hkb.Role("ba","B","A",False))
    obs=[]
    # Intermediate groups have fresh varying sizes, no hidden pair probe.
    group_assign=[];g=0
    while len(group_assign)<n:
        group_assign.extend([g]*rng.randint(2,max(2,int(n**.5)*2)));g+=1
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
        elif family=="intermediate":
            g=group_assign[i]
            s,role,o,src=f"a{g}","aa",f"a{i+1}",f"group{g}"
        elif family=="overlap":
            g=i//7;j=i%7
            a=f"a{g}";b=f"a{g+1}";u=f"b{g}";src=f"overlap{g//3}"
            s,role,o,src=(
               (a,"af",a,src),(a,"af",b,src),(a,"af",a,f"other{g}"),
               (a,"aa",b,src),(b,"aa",a,src),(a,"ab",u,src),(u,"ba",a,src))[j]
        else:
            if i>=1 and rng.random()<.14:
                prev=rng.choice(obs);s,role,o,src=prev.subject,prev.role,prev.obj,prev.source
            else:
                r=rng.choice(roles);role=r.name;width=max(2,n//16)
                s=f"{r.domain.lower()}{rng.randrange(width)}"
                o=f"{r.target.lower()}{rng.randrange(width)}"
                src=f"s{rng.randrange(4)}"
        obs.append(hkb.Fact(f"r{i:04d}","C",s,role,o,src))
    foreign=hkb.Fact("foreign","other","a0","af","a1","outside")
    world=hkb.Map(entities,roles,tuple(obs)+(foreign,))
    keys=[x.key for x in obs];rng.shuffle(keys)
    return world,tuple(keys)


def measure(world,keys):
    version=world.version;sv=world.scope_versions["C"];n=len(keys)
    kwargs=dict(owner="owner",generation=version,scope="C",scope_version=sv)
    t=time.perf_counter_ns()
    old=classify_fact_pairs(world,scope="C",version=version,scope_version=sv,keys=keys,budget=n+n*(n-1)//2)
    assert old.complete
    ob=build_selected_from_explicit_pairs(old.ids,old.compatible,old.forbidden,budget=10**9)
    old_ms=(time.perf_counter_ns()-t)/1e6
    assert ob.ok
    t=time.perf_counter_ns()
    grouped=grouped_fact_graph(world,keys=keys,budget=10**9,**kwargs)
    assert grouped.ok
    audit=verify_group_certificate(world,grouped,owner="owner",budget=10**9)
    assert audit.ok
    grouped_ms=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns()
    selected=select_fact_representation(world,keys=keys,budget=10**9,**kwargs)
    select_ms=(time.perf_counter_ns()-t)/1e6
    assert selected.ok
    assert (selected.graph.ids,selected.graph.rows,selected.graph.forbidden)==(ob.graph.ids,ob.graph.rows,ob.graph.forbidden)
    assert (grouped.graph.ids,grouped.graph.rows,grouped.graph.forbidden)==(ob.graph.ids,ob.graph.rows,ob.graph.forbidden)
    d=selected.decision;E=len(old.compatible)+len(old.forbidden)
    assert d.occupied_lower<=E<=d.occupied_upper
    assert d.positive_lower<=len(old.compatible)<=d.positive_upper
    assert d.forbidden_exact==len(old.forbidden)
    # Check cost intervals for BOTH routes even if never selected.
    # Fixed grouped builder differs from shared-inventory assembly by
    # initial pin+sort/read/tag preparation (24 scalar/record beyond the
    # selected path bit precharge); all remaining assembly identical.
    fixed_group_assembly=grouped.group_work-(8+3+4*n+n*(2+max(1,n.bit_length()))+24*n)
    assert fixed_group_assembly==d.grouped_assembly_work,(fixed_group_assembly,d)
    assert d.audit_lower<=audit.work<=d.audit_upper
    actual_group_increment=fixed_group_assembly+grouped.build_receipt.work+audit.work
    actual_pair_increment=(n*(n-1)//2)+(3+n*(n-1)//2+E)+4+ob.work
    assert d.grouped_lower<=actual_group_increment<=d.grouped_upper
    assert d.pair_lower<=actual_pair_increment<=d.pair_upper
    fixed_pair=old.work+ob.work;fixed_group=grouped.work+audit.work
    assert d.fixed_pair_lower<=fixed_pair
    if d.route=="grouped":
        assert selected.group_audit.ok and selected.work<fixed_pair
        assert selected.work==d.preflight_work+actual_group_increment
    else:
        assert selected.work==d.preflight_work+actual_pair_increment
        assert tuple((p.left,p.right,p.relation) for p in selected.pair_receipts)==tuple(
            (p.left,p.right,p.relation) for p in old.pair_receipts)
    exact=select_fact_representation(world,keys=keys,budget=selected.work,**kwargs)
    under=select_fact_representation(world,keys=keys,budget=selected.work-1,**kwargs)
    assert exact.ok and exact.work==selected.work
    assert under.status=="budget_exhausted" and not under.ok and under.graph is None
    assert world.version==version
    return [fixed_pair,fixed_group,selected.work,min(fixed_pair,fixed_group),
            d.route,d.reason,d.preflight_work,d.positive_lower,d.positive_upper,
            d.forbidden_exact,E,d.occupied_lower,d.occupied_upper,
            d.grouped_lower,d.grouped_upper,d.pair_lower,d.pair_upper,d.fixed_pair_lower,
            old.work,ob.work,grouped.work,audit.work,selected.route_work,
            selected.build_work,selected.audit_work,round(old_ms,5),round(grouped_ms,5),round(select_ms,5)]


def run():
    assert hashlib.sha256((HERE/"REPRESENTATION_SELECTOR_PROTOCOL.md").read_bytes()).hexdigest()==LOCK_HASH
    hkb,core_sha=load_hkb()
    rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for family in FAMILIES:
                world,keys=fixture(hkb,family,n,seed)
                measured=measure(world,keys)
                rows.append([seed,n,family]+measured)
    def summary(rr):
        old=sum(r[3] for r in rr);group=sum(r[4] for r in rr);sel=sum(r[5] for r in rr)
        return {"attempts":len(rr),"fixed_pair":old,"fixed_grouped_audited":group,"selected":sel,
                "offline_min_fixed":sum(r[6] for r in rr),"offline_regret":sum(r[5]-r[6] for r in rr),
                "strongest_fixed":"pair" if old<=group else "grouped",
                "grouped_selected":sum(r[7]=="grouped" for r in rr),
                "guaranteed_pair":sum(r[8]=="guaranteed_pair" for r in rr),
                "abstain_reference":sum(r[8]=="abstain_reference" for r in rr),
                "preflight_work_sum":sum(r[9] for r in rr),
                "exact_occupied_bound":sum(r[14]==r[15] for r in rr),
                "selected_below_pair":sum(r[5]<r[3] for r in rr),
                "selected_below_grouped":sum(r[5]<r[4] for r in rr),
                "median_pair_ms":round(statistics.median(r[28] for r in rr),5),
                "median_grouped_ms":round(statistics.median(r[29] for r in rr),5),
                "median_selected_ms":round(statistics.median(r[30] for r in rr),5)}
    summaries={}
    for family in ("ALL",)+FAMILIES:
        for n in (0,)+SIZES:
            rr=[r for r in rows if (family=="ALL" or r[2]==family) and (n==0 or r[1]==n)]
            summaries[f"{family}:{n or 'ALL'}"]=summary(rr)
    d={"scope":"actual pinned typed HKB Map authored fixtures; declared work, not native ATP or truth completeness",
       "protocol_sha256":LOCK_HASH,"hkb_core_sha256":core_sha,"summary":summaries,
       "row_columns":["seed","n","family","fixed_pair","fixed_grouped_audited","selected","offline_min_fixed",
          "route","reason","preflight_work","positive_lower","positive_upper","forbidden_exact","occupied_actual",
          "occupied_lower","occupied_upper","grouped_lower","grouped_upper","pair_lower","pair_upper",
          "fixed_pair_lower","fixed_pair_classification","fixed_pair_build","fixed_grouped_build",
          "fixed_group_audit","selected_route_work","selected_build_work","selected_audit_work",
          "pair_ms","grouped_ms","selected_ms"],"rows":rows}
    (HERE/"REPRESENTATION_SELECTOR_BENCHMARK.json").write_text(json.dumps(d,separators=(",",":"))+"\n")
    for f in ("ALL",)+FAMILIES:print(f,summaries[f"{f}:ALL"])


if __name__=="__main__":
    run()
