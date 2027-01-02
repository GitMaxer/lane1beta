"""Fresh actual-Map verified-view/shape selector benchmark."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

try:
    from .view_representation_selector import select_verified_view_representation
    from .representation_selector import select_fact_representation
    from .grouped_fact_masks import grouped_fact_graph,verify_group_certificate
    from .constructor_selector import build_selected_from_explicit_pairs
    from .fact_compatibility import classify_fact_pairs
    from .extraction import GraphRequest,ExtractionBudget,extract_view,verify_current_view
    from .benchmark_representation_selector import fixture
except ImportError:
    from view_representation_selector import _verified_view_select
    from representation_selector import select_fact_representation
    from grouped_fact_masks import grouped_fact_graph,verify_group_certificate
    from constructor_selector import build_selected_from_explicit_pairs
    from benchmark_representation_selector import fixture
    parent=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
    if parent:sys.path.insert(0,parent)
    from test_pkg.fact_compatibility import classify_fact_pairs
    from test_pkg.extraction import GraphRequest,ExtractionBudget,extract_view,verify_current_view

HERE=Path(__file__).parent
LOCK_HASH="9025231a53afd9a8a5029e436f5fbda71d1d5864330dd449bf4ddf12e232af43"
SEEDS=(11101,11103,11107)
SIZES=(1,2,4,6,8,10,12,16,32,64,128)
FAMILIES=("sparse","dense","forbidden_heavy","typed_chain","mixed")


def load_hkb():
    path=os.environ["GOA_HKB_CORE_PATH"]
    spec=importlib.util.spec_from_file_location("goa_view_selector_benchmark_hkb",path)
    hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
    spec.loader.exec_module(hkb)
    return hkb,hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure(world,keys):
    version=world.version;sv=world.scope_versions["C"];n=len(keys)
    current=[world.records[key] for key in keys] # fixture request construction, not solver scan
    subjects=tuple(sorted({f.subject for f in current}))
    roles=tuple(r.name for r in world.roles)
    req=GraphRequest("owner",version,"C",roles,1,subjects=subjects,expected_scope_version=sv)
    eb=ExtractionBudget(max_work_units=10**8,max_edges=max(1,n),max_nodes=max(2,2*n+2),
                      max_seeds=max(1,n),max_lookups=max(16,n*len(roles)),
                      max_rows=max(1,n),max_role_checks=max(16,n*len(roles)))
    t=time.perf_counter_ns();view=extract_view(world,req,eb,owner="owner")
    extract_ms=(time.perf_counter_ns()-t)/1e6
    assert view.complete and set(e.id for e in view.edges)==set(keys)
    view_keys=tuple(e.id for e in view.edges)
    t=time.perf_counter_ns();v=verify_current_view(world,view,eb,owner="owner")
    verify_ms=(time.perf_counter_ns()-t)/1e6
    assert v.ok
    kwargs=dict(owner="owner",generation=version,scope="C",scope_version=sv)
    t=time.perf_counter_ns()
    old=classify_fact_pairs(world,scope="C",version=version,scope_version=sv,keys=view_keys,budget=n+n*(n-1)//2)
    assert old.complete
    ob=build_selected_from_explicit_pairs(old.ids,old.compatible,old.forbidden,budget=10**9)
    old_ms=(time.perf_counter_ns()-t)/1e6
    assert ob.ok
    t=time.perf_counter_ns()
    grouped=grouped_fact_graph(world,keys=view_keys,budget=10**9,**kwargs)
    assert grouped.ok
    audit=verify_group_certificate(world,grouped,owner="owner",budget=10**9)
    assert audit.ok
    grouped_ms=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns()
    prior=select_fact_representation(world,keys=view_keys,budget=10**9,**kwargs)
    prior_ms=(time.perf_counter_ns()-t)/1e6
    assert prior.ok
    call=(lambda cap:select_verified_view_representation(world,view,eb,owner="owner",total_budget=cap)) if __package__ else (
          lambda cap:_verified_view_select(world,view,eb,"owner",cap,verify_current_view))
    t=time.perf_counter_ns();new=call(10**9);new_ms=(time.perf_counter_ns()-t)/1e6
    assert new.ok and new.verification_work==v.work_units
    result=new.representation
    exp=(ob.graph.ids,ob.graph.rows,ob.graph.forbidden)
    for graph in (grouped.graph,prior.graph,result.graph):
        assert (graph.ids,graph.rows,graph.forbidden)==exp
    E=len(old.compatible)+len(old.forbidden)
    d=result.decision;gate=new.shape_gate;assert gate is not None
    if gate.provable_reference:
        assert d is None and old.work+ob.work<=gate.pessimistic_fixed_pair_upper<=gate.optimistic_grouped_lower
        assert result.reason=="shape_abstain_reference"
    else:
        assert d.occupied_lower<=E<=d.occupied_upper
        assert d.forbidden_exact==len(old.forbidden)
        # Actual route intervals checked by selector; independently check
        # both candidate intervals against equivalent fixed work.
        fixed_group_assembly=grouped.group_work-(8+3+4*n+n*(2+max(1,n.bit_length()))+24*n)
        assert fixed_group_assembly==d.grouped_assembly_work
        actual_group_increment=fixed_group_assembly+grouped.build_receipt.work+audit.work
        actual_pair_increment=(n*(n-1)//2)+(3+n*(n-1)//2+E)+4+ob.work
        assert d.audit_lower<=audit.work<=d.audit_upper
        assert d.grouped_lower<=actual_group_increment<=d.grouped_upper
        assert d.pair_lower<=actual_pair_increment<=d.pair_upper
        if d.route=="grouped":
            assert result.group_audit.ok and result.grouped.certificate.closed_view_checked
            assert result.work<old.work+ob.work
    if result.grouped is None:
        assert tuple((p.left,p.right,p.relation) for p in result.pair_receipts)==tuple(
            (p.left,p.right,p.relation) for p in old.pair_receipts)
    exact=call(new.work);under=call(new.work-1)
    assert exact.ok and exact.work==new.work
    assert not under.ok and under.representation.graph is None and under.work<=under.total_budget
    assert world.version==version
    common=view.cost.work_units+v.work_units
    fixed_pair=old.work+ob.work;fixed_group=grouped.work+audit.work
    return [view.cost.work_units,v.work_units,fixed_pair,fixed_group,prior.work,result.work,
            min(fixed_pair,fixed_group),common+fixed_pair,common+fixed_group,common+prior.work,
            view.cost.work_units+new.work,prior.preflight_work,result.preflight_work,
            int(gate.provable_reference),gate.optimistic_grouped_lower,gate.pessimistic_fixed_pair_upper,
            "grouped" if result.grouped is not None else "pair",result.reason,E,
            round(extract_ms,5),round(verify_ms,5),round(old_ms+verify_ms,5),
            round(grouped_ms+verify_ms,5),round(prior_ms+verify_ms,5),round(new_ms,5)]


def run():
    assert hashlib.sha256((HERE/"VIEW_SELECTOR_PROTOCOL.md").read_bytes()).hexdigest()==LOCK_HASH
    hkb,sha=load_hkb();rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for family in FAMILIES:
                world,keys=fixture(hkb,family,n,seed)
                measured=measure(world,keys)
                rows.append([seed,n,family]+measured)
    def summary(rr):
        return {"attempts":len(rr),"common_extraction":sum(r[3] for r in rr),"common_verification":sum(r[4] for r in rr),
                "fixed_pair":sum(r[5] for r in rr),"fixed_grouped_audited":sum(r[6] for r in rr),
                "prior_selector":sum(r[7] for r in rr),"view_selector":sum(r[8] for r in rr),
                "offline_min_fixed":sum(r[9] for r in rr),"fixed_pair_incl_common":sum(r[10] for r in rr),
                "fixed_grouped_incl_common":sum(r[11] for r in rr),"prior_incl_common":sum(r[12] for r in rr),
                "view_selector_incl_common":sum(r[13] for r in rr),
                "prior_preflight":sum(r[14] for r in rr),"view_preflight":sum(r[15] for r in rr),
                "shape_reference":sum(r[16] for r in rr),"grouped_selected":sum(r[19]=="grouped" for r in rr),
                "guaranteed_pair":sum(r[20]=="guaranteed_pair" for r in rr),
                "abstain_reference":sum(r[20]=="abstain_reference" for r in rr),
                "view_below_prior":sum(r[8]<r[7] for r in rr),
                "view_below_fixed_pair":sum(r[8]<r[5] for r in rr),
                "view_below_fixed_group":sum(r[8]<r[6] for r in rr),
                "median_pair_verify_ms":round(statistics.median(r[24] for r in rr),5),
                "median_grouped_verify_ms":round(statistics.median(r[25] for r in rr),5),
                "median_prior_verify_ms":round(statistics.median(r[26] for r in rr),5),
                "median_view_verify_ms":round(statistics.median(r[27] for r in rr),5)}
    summaries={}
    for family in ("ALL",)+FAMILIES:
        for n in (0,)+SIZES:
            rr=[r for r in rows if (family=="ALL" or r[2]==family) and (n==0 or r[1]==n)]
            summaries[f"{family}:{n or 'ALL'}"]=summary(rr)
    d={"scope":"actual pinned typed HKB Map verified-view authored fixtures; declared work, not native ATP or truth completeness",
       "protocol_sha256":LOCK_HASH,"hkb_core_sha256":sha,"summary":summaries,
       "row_columns":["seed","n","family","common_extraction","common_verification",
           "fixed_pair","fixed_grouped_audited","prior_selector","view_selector","offline_min_fixed",
           "fixed_pair_incl_common","fixed_grouped_incl_common","prior_incl_common","view_incl_common",
           "prior_preflight","view_preflight","shape_reference","shape_group_lower","shape_pair_upper",
           "route","reason","occupied_actual","extract_ms","verify_ms","pair_verify_ms",
           "grouped_verify_ms","prior_verify_ms","view_verify_ms"],"rows":rows}
    (HERE/"VIEW_SELECTOR_BENCHMARK.json").write_text(json.dumps(d,separators=(",",":"))+"\n")
    for f in ("ALL",)+FAMILIES:print(f,summaries[f"{f}:ALL"])


if __name__=="__main__":
    run()
