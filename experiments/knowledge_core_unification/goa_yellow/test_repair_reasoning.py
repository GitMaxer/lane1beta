import os
from pathlib import Path
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_repair_reasoning import named,small_fixture,scale_fixture,oracle,compare,FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .repair_reasoning import analyze_repairs,verify_repair_analysis,certified_repair_analysis

@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)

def prep(core,case):
    w,q,laws=case;b=bind_hkb_read(core.read);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);return b,w,p,q,laws

def run(c,shared=False,indexed=False,budget=FULL):return analyze_repairs(*c,budget=budget,shared=shared,indexed=indexed)
def verify(c,r,**kw):
    b,w,p,q,laws=c;return verify_repair_analysis(b,w,laws,r,pin=p,query=q,budget=FULL,**kw)

def test_exact_named_invariant_alternative_unknown_and_refusal(core):
    outcomes={}
    for name,w,q,laws in named(core):
        c=prep(core,(w,q,laws));r=run(c,True,True);assert compare(r,oracle(w,q,laws));outcomes[name]=r
        if r.complete:assert verify(c,r).ok and not r.hkb_support and not r.execution_permitted and not r.write_permitted
    r=outcomes['invariant_converging_conflict'];assert r.invariant==('d',) and r.repair_assignments==2 and all(c.status=='conditional' for c in r.cases)
    s=next(s for s in r.slots if s.conflict);assert len(dict(s.groups)['b'])==2 # preserve corroboration, no source selection
    assert outcomes['missing_branch_not_negative'].invariant==() and outcomes['missing_branch_not_negative'].alternatives==('d',)
    assert outcomes['derived_conflict_not_pruned'].status=='repair_conflict_hypothesis' and outcomes['derived_conflict_not_pruned'].invariant==()
    assert outcomes['guard_conflict_same_slot_correlated'].repair_assignments==4
    assert outcomes['same_slot_twice_correlated'].alternatives==('a','c') # no mixed p(a) choices
    assert outcomes['unrelated_conflict_not_enumerated'].repair_assignments==2
    assert outcomes['stale_law'].status==outcomes['recursive_refusal'].status=='refused'

def test_indexed_and_scalar_exact_repair_partition(core):
    for seed in range(19300,19330):
        case=small_fixture(core,seed);c=prep(core,case);expected=oracle(*case)
        for shared,indexed in ((False,False),(True,False),(True,True)):
            r=run(c,shared,indexed);assert compare(r,expected)
            if r.complete:assert verify(c,r).ok

def test_forged_receipt_wrong_branch_mix_and_omission(core):
    _,w,q,laws=next(x for x in named(core) if x[0]=='invariant_converging_conflict');c=prep(core,(w,q,laws));r=run(c);assert verify(c,r).ok
    i=next(n.id for n in r.nodes if n.kind=='observed_in_repair' and len(n.receipts)==2);n=r.nodes[i]
    forged=replace(r,nodes=r.nodes[:i]+(replace(n,receipts=n.receipts[:-1]),)+r.nodes[i+1:]);assert not verify(c,forged,completeness=False).ok
    a,b=r.cases;assert a.values[0][0]==b.values[0][0]
    forged=replace(r,cases=(replace(a,values=b.values),b));assert not verify(c,forged,completeness=False).ok # incompatible p choice
    forged=replace(r,cases=r.cases[:-1]);assert not verify(c,forged).ok
    forged=replace(r,invariant=('invented',));assert not verify(c,forged).ok
    forged=replace(r,slots=tuple(s for s in r.slots if not s.conflict));assert not verify(c,forged).ok
    b,w,p,q,laws=c;new=w.revise(retract=('f0',));assert not verify_repair_analysis(b,new,laws,r,pin=p,query=q,budget=FULL).ok
    assert not run((b,w,p,q,laws[:-1])).complete

def test_adaptive_cylinder_coverage_and_caps(core):
    c=prep(core,scale_fixture(core,5,'branch_missing'));r=run(c,True,True);assert r.complete and r.repair_assignments==32 and len(r.cases)==13 and sum(x.multiplicity for x in r.cases)==32 and verify(c,r).ok
    for field in ('max_conflict_slots','max_choices_per_slot','max_repairs','max_rows','max_slots','max_states','max_proof_nodes','max_case_values'):
        x=run(c,True,True,replace(FULL,**{field:0}));assert not x.complete and not x.invariant and not x.alternatives and not x.cases and not x.nodes
    # Cache cap fallback is exact, not an epistemic cutoff.
    x=run(c,True,True,replace(FULL,max_cache_entries=0,max_cache_items=0));assert x.complete and compare(x,oracle(c[1],c[3],c[4]))

def test_exact_pooled_budget_no_unverified_invariance(core):
    _,w,q,laws=next(x for x in named(core) if x[0]=='invariant_converging_conflict');c=prep(core,(w,q,laws))
    r=certified_repair_analysis(*c,budget=FULL,total_work_units=FULL.max_work_units);assert r.complete and r.result.invariant==('d',)
    for cap in range(r.work):
        x=certified_repair_analysis(*c,budget=FULL,total_work_units=cap);assert not x.complete and x.result is None and x.work<=cap
    assert certified_repair_analysis(*c,budget=FULL,total_work_units=r.work).complete

def test_independent_partition_certificate_overlap_and_leaf_closure(core):
    from .repair_reasoning import RepairCase
    for name,w,q,laws in named(core):
        c=prep(core,(w,q,laws));r=run(c,True,True)
        if r.complete:assert verify(c,r,completeness_mode='partition').ok
    _,w,q,laws=next(x for x in named(core) if x[0]=='guard_conflict_same_slot_correlated');c=prep(core,(w,q,laws));r=run(c,True,True);assert r.repair_assignments==4
    ch=r.cases[0].choices;assert len(ch)==2
    # Two distinct partial cylinders each weight2 but overlap, so sum=4 is
    # insufficient. No positive witnesses in fake unknown leaves to shortcut.
    fake=replace(r,status='unknown',invariant=(),alternatives=(),cases=(RepairCase((ch[0],),'unknown',(),None,(),2),RepairCase((ch[1],),'unknown',(),None,(),2)))
    assert not verify(c,fake,completeness_mode='partition').ok
    assert not verify(c,replace(r,cases=r.cases[:-1]),completeness_mode='partition').ok
    assert not verify(c,replace(r,slots=r.slots[:-1]),completeness_mode='partition').ok
    # Empty required slot contributes no witness node; omission still fails
    # independent leaf closure even after deleting diagnostic missing marker.
    _,w,q,laws=next(x for x in named(core) if x[0]=='missing_branch_not_negative');c=prep(core,(w,q,laws));r=run(c,True,True);s=next(s for s in r.slots if not s.groups and (s.subject,s.predicate)==('c','q'));bad=replace(r,slots=tuple(x for x in r.slots if x!=s),cases=tuple(replace(x,missing=tuple(k for k in x.missing if k!=('c','q'))) for x in r.cases));assert not verify(c,bad,completeness_mode='partition').ok

def test_partition_pooled_large_and_exact_cap(core):
    c=prep(core,scale_fixture(core,7,'prefix'));r=certified_repair_analysis(*c,budget=FULL,total_work_units=FULL.max_work_units,shared=True,indexed=True,completeness_mode='partition')
    assert r.complete and r.result.invariant==('x7',) and r.result.repair_assignments==128
    x=certified_repair_analysis(*c,budget=FULL,total_work_units=r.work-1,shared=True,indexed=True,completeness_mode='partition');assert not x.complete and x.result is None and x.work<=r.work-1
    assert certified_repair_analysis(*c,budget=FULL,total_work_units=r.work,shared=True,indexed=True,completeness_mode='partition').complete
