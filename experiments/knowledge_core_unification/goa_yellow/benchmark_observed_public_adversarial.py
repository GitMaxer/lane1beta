"""Current public observed graph/source exact integrity and cap stress.

No monkeypatch of trusted internals. Actual pinned HKB Maps and raw finite
slot/assignment/source oracles. Optional digest compares exact valid ordinary
behavior/charge with the frozen pre-guard source under PYTHONHASHSEED=0.
"""
import argparse,json,hashlib
from collections import Counter
from pathlib import Path
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .observed_conjunctive import PatternBudget
from .observed_factorized import FactorizedIntent,FactorizedBudget
from .observed_treewidth import TreewidthIntent,TreewidthBudget
from .observed_cutset import CutsetIntent,CutsetBudget
from .observed_distinct_sources import DistinctSourceIntent
from .cognitive_menu import (dispatch,ObservedConjunctiveIntent,ObservedFactorizedIntent,ObservedTreewidthCountIntent,
                             ObservedCutsetCountIntent,ObservedSourceAllocationIntent,ResourceHint)
from .fast_menu import dispatch as fast_dispatch
from .test_observed_exact_hkb_components import direct
from .test_observed_treewidth import fixture
from .test_observed_conjunctive import raw_oracle
from .test_observed_distinct_sources import check as dcheck
from .test_observed_source_capacity import check as ccheck
from .test_observed_source_stability import check as scheck,raw_stability
from .test_observed_source_resilience import check as rcheck,raw_resilience
from .law_catalog import MAX_WORK

def intents(p,order,kind,selected):
    for method in ('hash','hash_mrv'):yield ObservedConjunctiveIntent(p,method)
    sep={'path3':('x1',),'path4':('x1','x2'),'triangle':('x0','x1'),'square':('x0','x2')}.get(kind)
    if sep:
        for method,qualification in (('separator','full_cartesian'),('separator_adaptive','support_keys'),('enumerate','support_keys'),('enumerate_independent','full_cartesian')):
            yield ObservedFactorizedIntent(FactorizedIntent(p,sep,method!='enumerate_independent',selected),method,qualification)
            if method!='enumerate_independent':yield ObservedFactorizedIntent(FactorizedIntent(p,sep,True,expand_all=True),method,qualification)
    for method in ('bucket','stream_hash'):
        yield ObservedTreewidthCountIntent(TreewidthIntent(p,order,method=='bucket',selected),method)
        yield ObservedTreewidthCountIntent(TreewidthIntent(p,order,method=='bucket',expand_all=True),method)
    cut=('x0',);residual=tuple(x for x in order if x not in cut)
    for method in ('condition_bucket','condition_stream','condition_grouped'):
        yield ObservedCutsetCountIntent(CutsetIntent(p,cut,residual,True,selected),method)
        yield ObservedCutsetCountIntent(CutsetIntent(p,cut,residual,True,expand_all=True),method)
    for t in selected:
        q=DistinctSourceIntent(p,t)
        for obj,method in (('distinct','augment'),('distinct','augment_free_first'),('capacity','kuhn'),('capacity','kuhn_free_first'),
                           ('stability','alternating'),('resilience','subset_bitset'),('resilience','subset_incidence')):
            yield ObservedSourceAllocationIntent(q,obj,method)

def check_graph(i,d,truth,slots,stats):
    if type(i)is ObservedConjunctiveIntent:
        if d.complete_observed_enumeration:
            assert (d.patterns,d.slots)==(truth,slots);stats['complete_pattern_checks']+=len(truth)
        else:assert not(d.patterns or d.slots or d.current_edges)
        return
    if not d.count_independently_verified:
        assert d.pattern_count is None and not(d.slots or d.current_edges or d.selected or d.expanded_patterns)
        for k in ('blocks','tables','conditions'):assert not getattr(d,k,())
        return
    assert (d.pattern_count,d.slots)==(len(truth),slots) and d.current_pin_verified
    stats['exact_count_checks']+=1;stats['count_oracle_sum']+=len(truth);stats['zero_counts']+=int(not truth)
    if type(i)is ObservedCutsetCountIntent:
        assert d.condition_coverage_independently_verified and d.conditions_checked==d.cutset_universe
        if i.method=='condition_grouped':assert d.class_membership_independently_verified
        if d.condition_output_independently_verified:
            assert len(d.conditions)==d.cutset_universe and sum(x.pattern_count for x in d.conditions)==len(truth)
        else:assert not d.conditions
    if type(i)is ObservedTreewidthCountIntent:
        assert d.decomposition_independently_verified
        if d.tables_independently_verified:assert d.message_cells==sum(len(x.entries) for x in d.tables)
        else:assert not d.tables
    if type(i)is ObservedFactorizedIntent:
        if d.blocks_independently_verified:
            import math
            assert sum(math.prod(len(z) for z in block.free_choices) for block in d.blocks)==len(truth)
        else:assert not d.blocks
    if d.selection_independently_verified:
        by={p.subjects:p for p in truth}
        assert tuple(s.subjects for s in d.selected)==i.task.selected_assignments
        assert tuple(s.observed for s in d.selected)==tuple(by.get(t) for t in i.task.selected_assignments)
        stats['selected_checks']+=len(d.selected)
    else:assert not d.selected
    if d.expansion_independently_verified:
        assert d.expanded_patterns==truth;stats['expanded_checks']+=len(d.expanded_patterns)
    else:assert not d.expanded_patterns

def check_source(w,i,d,cap,stats):
    if i.objective=='distinct':dcheck(w,i.task,d,cap)
    elif i.objective=='capacity':ccheck(w,i.task,d,cap)
    elif i.objective=='stability':scheck(w,i.task,d,cap,raw_stability(w,i.task))
    else:rcheck(w,i.task,d,cap,raw_resilience(w,i.task))
    if d.qualified:
        stats['source_diagnostic_checks']+=1
        stats['unknown_source_diagnostics']+=int(d.status=='unqualified_observed_pattern')
        if i.objective=='resilience' and d.resilience_independently_verified:stats['zero_deletion_cuts']+=int(d.minimum_removals==0)

def run(a):
    c=load_core(a.hkb_core);b=bind_hkb_read(c.read);digest=hashlib.sha256();stats=Counter();versions=set()
    def one(w,i,cap,truth,slots,resources=None,fast=False):
        r=dispatch(w,i,budget=cap,hkb_binding=b,resources=resources)
        assert not(r.execution_permitted or r.independently_certified)
        assert 0<=r.charged<=r.effective_budget<=cap
        d=direct(b,w,i,r.effective_budget);assert r.result==d,(r.status,d.status)
        if type(i)is ObservedSourceAllocationIntent:check_source(w,i,d,r.effective_budget,stats)
        else:check_graph(i,d,truth,slots,stats)
        if fast:assert r==fast_dispatch(w,i,budget=cap,hkb_binding=b,resources=resources);stats['fast_parity']+=1
        digest.update(repr((r.status,r.reason,r.charged,r.result)).encode('utf-8'));stats['public_direct_cap_checks']+=1
        return r
    for family,kind in enumerate(('path3','triangle','square','path4','star6','edge_chain')):
        for j,regime in enumerate(('dense','functional','filtered','conflict','missing','sparse','complete','skew')):
            w,p,order=fixture(c,13137000+family*100+j,3+(j%2),kind,regime);p=replace(p,strict_singleton=j%3==0);versions.add(w.version)
            truth,slots=raw_oracle(w,p);stats['raw_slot_oracles']+=len(slots);stats['raw_pattern_oracles']+=len(truth)
            chosen=tuple(dict.fromkeys(([truth[0].subjects] if truth else [])+[tuple(v.subjects[-1] for v in p.variables)]))
            all_i=tuple(intents(p,order,kind,chosen))
            for i in all_i:
                full=one(w,i,100000,truth,slots,fast=True)
                for cap in sorted(set((0,1,16,128,512,1024,4096,max(0,full.charged-1),full.charged))):
                    one(w,i,cap,truth,slots)
                for atp,ado in ((0,255),(10,250),(255,0)):
                    one(w,i,100000,truth,slots,resources=ResourceHint(p.owner,p.generation,atp,ado))
            # Selection/count/output caps and malformed stale/foreign inputs,
            # all actual valid ordinary HKB Map construction.
            for i in all_i:
                if type(i)is ObservedSourceAllocationIntent:
                    # Zero row cap: no current positive source diagnostics.
                    lim=replace(i,limits=PatternBudget(max_rows=0))
                    z=one(w,lim,100000,truth,slots)
                    assert not getattr(z.result,'resilience_independently_verified',False)
                elif type(i)is ObservedConjunctiveIntent:
                    lim=replace(i,limits=PatternBudget(max_patterns=0));one(w,lim,100000,truth,slots)
                elif type(i)is ObservedFactorizedIntent:
                    lim=replace(i,limits=replace(i.limits,max_count=0,max_selected=0,max_blocks=0))
                    one(w,lim,100000,truth,slots)
                    if i.task.selected_assignments:
                        bad=replace(i,task=replace(i.task,selected_assignments=(('foreign',)+chosen[0][1:],)))
                        r=dispatch(w,bad,budget=100000,hkb_binding=b);assert r.status=='refused';stats['outside_selection_refused']+=1
                elif type(i)is ObservedTreewidthCountIntent:
                    lim=replace(i,limits=replace(i.limits,max_count=0,max_selected=0,max_output_cells=0));one(w,lim,100000,truth,slots)
                    if i.task.selected_assignments:
                        bad=replace(i,task=replace(i.task,selected_assignments=(('foreign',)+chosen[0][1:],)))
                        r=dispatch(w,bad,budget=100000,hkb_binding=b);assert r.status=='refused';stats['outside_selection_refused']+=1
                elif type(i)is ObservedCutsetCountIntent:
                    lim=replace(i,limits=replace(i.limits,max_condition_output=0,tree=replace(i.limits.tree,max_count=0,max_selected=0)))
                    one(w,lim,100000,truth,slots)
                    if i.task.selected_assignments:
                        bad=replace(i,task=replace(i.task,selected_assignments=(('foreign',)+chosen[0][1:],)))
                        r=dispatch(w,bad,budget=100000,hkb_binding=b);assert r.status=='refused';stats['outside_selection_refused']+=1
                # One precise wrong scope pin per method, generation unchanged.
                if type(i)is ObservedConjunctiveIntent:bad=replace(i,task=replace(p,scope_version='wrong'))
                else:bad=replace(i,task=replace(i.task,pattern=replace(p,scope_version='wrong')))
                assert dispatch(w,bad,budget=100000,hkb_binding=b).status=='refused';stats['stale_scope_refused']+=1
                assert dispatch(w,i,budget=100000,hkb_binding=replace(b)).status=='refused';stats['unissued_binding_refused']+=1
                assert dispatch(w,i,budget=MAX_WORK+1,hkb_binding=b).status=='refused';stats['oversize_cap_refused']+=1
            r0=w.facts[0];changed=w.revise(retract=(r0.key,),add=(replace(r0,source=r0.source+'-revised'),))
            for i in all_i:
                assert dispatch(changed,i,budget=100000,hkb_binding=b).status=='refused';stats['stale_generation_refused']+=1
    out=dict(core_sha=PINNED_CORE_SHA256,actual_maps=len(versions),ordinary_result_charge_sha256=digest.hexdigest(),wrong=0,**stats)
    Path(a.json).write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--json',required=True);run(p.parse_args())
