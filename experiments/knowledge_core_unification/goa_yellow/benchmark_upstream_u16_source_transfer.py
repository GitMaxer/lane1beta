"""U16 author fixtures: exact conditional source masks/cuts vs literal
flat-path exclusion oracle; empirical HKB support remains separate.
No Map edits other than immutable original author fixture construction.
"""
import argparse,json
from collections import Counter
from itertools import combinations
from pathlib import Path
from .benchmark_upstream_u16_transfer import load_reference,collect,collect_audit,OWNER
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog,CatalogBudget
from .proofs import Query
from .nested_source_batch import SourceExclusionRequest,qualify_nested_source_batch
from .nested_source_cuts import CutBudget,minimal_source_cuts
from .nested_evidence_obligations import plan_nested_evidence
from .repair_reasoning import certified_repair_analysis

CAP=1000000;CB=CatalogBudget();CUT=CutBudget(max_cut_size=2)
CONFLICTS={'collision','dependent_mismatch','map_conflict','path_conflict','law_conflict'}

def literal_paths(w,scope,sub,head,laws,excluded):
    """Independent literal flat-path enumeration (not GOA masks or HKB read).
    No fixture mutation; current actual Fact tuples only. Applicable only
    under independently qualified unfiltered base and flat declared grammar.
    """
    if any(l.head!=head or head in l.path or (l.guard and l.guard[0]==head) for l in laws):
        raise ValueError('unsupported original nonflat grammar')
    proofs=[]
    for law in laws:
        fit=frozenset(law.sources)
        if fit&excluded or any(w.scope_versions.get(k)!=v for k,v in law.fit_versions):continue
        if law.guard:
            role,val=law.guard
            states=[(sub,frozenset((f.source,))) for f in w.lookup(scope,sub,role) if f.obj==val and f.source not in excluded|fit]
        else:states=[(sub,frozenset())]
        for role in law.path:
            nxt=[]
            for obj,groups in states:
                for f in w.lookup(scope,obj,role):
                    if f.source not in excluded|fit:nxt.append((f.obj,groups|{f.source}))
            states=nxt
        proofs.extend((obj,groups,fit) for obj,groups in states)
    return tuple(proofs)

def oracle_candidates(w,scope,sub,head,laws,excluded):
    excluded=frozenset(excluded);proofs=literal_paths(w,scope,sub,head,laws,excluded)
    expected={};footprints={}
    for f in w.lookup(scope,sub,head):
        key=(f.obj,f.source)
        if f.source in excluded:
            expected[key]='excluded_head_group';continue
        eligible={groups|fit|{f.source} for val,groups,fit in proofs if val==f.obj and f.source not in groups|fit}
        expected[key]='independent_conditional' if eligible else 'no_independent_derivation'
        footprints.setdefault(f.obj,set()).update(eligible)
    return expected,{obj:{x for x in fp if not any(y<x for y in fp)} for obj,fp in footprints.items()}

def brute_minimal(fp,bound):
    if not fp:return set()
    uni=sorted(set().union(*fp));out=set()
    for n in range(1,min(bound,len(uni))+1):
        for xs in combinations(uni,n):
            x=frozenset(xs)
            if all(x&f for f in fp) and not any(y<x for y in out):out.add(x)
    return out

def run(root):
    core,t,bench,worlds,pins=load_reference(root);binding=bind_hkb_read(core.read)
    cases,split,laws=collect(core,t,bench,worlds)
    # Scope and held support diagnostics before opening author's hidden labels.
    rows=[];cut_rows=[];diagnostic_rows=[];errors=[];sample=Counter()
    def evaluate(panel):
        for label,w,decl,s,sub,oracle_budget,oracle in panel:
            before=w.version;head=decl[0].head;q=Query(sub,head)
            if oracle.status=='deferred':
                rows.append(dict(case=label,scope=s,subject=sub,oracle=oracle.status,licensed=False,reason='upstream_deferred_budget_not_equated'));continue
            # Fixed first 2 queries per ORIGINAL label+oracle status, plus
            # every author ScopeTest/chess. Declared before GOA outputs.
            stratum=(label,oracle.status);do_cut=not label.startswith('benchmark:') or sample[stratum]<2;sample[stratum]+=1
            pin,_=caller_catalog_pin(binding,w,decl,owner=OWNER,context=s,budget=CB)
            cat=issue_law_catalog(binding,w,decl,pin,CB).catalog
            if cat is None:
                rows.append(dict(case=label,scope=s,subject=sub,oracle=oracle.status,licensed=False,reason='catalog_refused'));continue
            # Explicit diagnostic request masks, no edits. Source group from
            # current observed head inventory and fit declaration, if present.
            heads=tuple(sorted({(f.obj,f.source) for f in w.lookup(s,sub,head)}))
            fit=sorted({g for l in decl for g in l.sources})
            masks=[()]
            if heads:masks.append((heads[0][1],))
            if fit and (fit[0],) not in masks:masks.append((fit[0],))
            requests=tuple(SourceExclusionRequest(str(i),m) for i,m in enumerate(masks))
            batch=qualify_nested_source_batch(w,q,requests,binding=binding,catalog=cat,pin=pin,laws=decl,total_work_units=CAP)
            assert not batch.execution_permitted and not batch.hkb_support_qualified and not batch.write_permitted and batch.work_units<=CAP
            rec=dict(case=label,scope=s,subject=sub,oracle=oracle.status,oracle_independent=any(tr.independent for tr in oracle.traces),
                base_status=batch.base.status if batch.base else None,status=batch.status,reason=batch.reason,requests=len(requests),complete=batch.complete_requests,work=batch.work_units)
            observed_fp=None;positive=0;licensed=False;matches=0
            for outcome in batch.outcomes:
                d=outcome.diagnostic
                if d is None:continue
                if not batch.final_current_pin_verified or not d.support_complete or d.hkb_support_qualified or d.execution_permitted:errors.append(('qualified_flag',label,sub));continue
                licensed=True;excluded=outcome.request.caller_exclusions
                expected,fp=oracle_candidates(w,s,sub,head,decl,excluded)
                supplied={(c.object,c.head_group):c.status for c in d.candidates}
                if supplied!=expected:errors.append(('literal_source_candidate_mismatch',label,sub,excluded,expected,supplied))
                else:matches+=1
                if not excluded:
                    observed_fp=fp;positive=sum(v=='independent_conditional' for v in supplied.values())
                    # Supported upstream and compatible structural source
                    # witness agree in these flat positive cases. Never
                    # relabel GOA diagnostic as empirical support.
                    if oracle.status=='supported' and not positive:errors.append(('upstream_support_without_conditional',label,sub))
                    if oracle.status in ('dependent_match','unknown') and positive:errors.append(('unexpected_conditional_positive',label,sub))
                if oracle.status in CONFLICTS:errors.append(('conflict_source_diagnostic_qualified',label,sub))
            rec.update(licensed=licensed,matched_requests=matches,baseline_independent_candidates=positive)
            rows.append(rec)
            if do_cut:
                targets=sorted({obj for obj,g in heads} or set(oracle.values))
                if not targets:cut_rows.append(dict(case=label,scope=s,subject=sub,oracle=oracle.status,status='no_authored_target',complete=False))
                for target in targets:
                    cut=minimal_source_cuts(w,q,target=target,binding=binding,catalog=cat,pin=pin,laws=decl,total_work_units=CAP,cut_budget=CUT)
                    assert not cut.execution_permitted and not cut.write_permitted and not cut.hkb_support_qualified and not cut.source_authority
                    row=dict(case=label,scope=s,subject=sub,oracle=oracle.status,target=target,status=cut.status,reason=cut.reason,complete=cut.complete,work=cut.work,cuts=len(cut.cuts))
                    if cut.complete:
                        if observed_fp is None:errors.append(('unlicensed_cut',label,sub))
                        else:
                            fp=observed_fp.get(target,set());expected=brute_minimal(fp,CUT.max_cut_size)
                            row['literal_match']=set(map(frozenset,cut.footprints))==fp and {frozenset(c.groups) for c in cut.cuts}==expected
                            if not row['literal_match']:errors.append(('cut_literal_mismatch',label,sub,target))
                            checks=0;ok=True
                            for c in cut.cuts:
                                mask=frozenset(c.groups)
                                _,removed_fp=oracle_candidates(w,s,sub,head,decl,mask)
                                ok&=not bool(removed_fp.get(target));checks+=1
                                if {g for g,_ in c.minimality}!=mask:ok=False
                                for removed,witness in c.minimality:
                                    subset=mask-{removed};_,survivors=oracle_candidates(w,s,sub,head,decl,subset)
                                    # Author flat paths: validate the exact
                                    # supplied surviving original footprint,
                                    # not just existence of a different proof.
                                    all_surviving={leaf|fit|{g} for obj,g in heads if obj==target and g not in subset
                                        for v,leaf,fit in literal_paths(w,s,sub,head,decl,subset)
                                        if v==target and g not in leaf|fit}
                                    ok&=bool(survivors.get(target)) and frozenset(witness) in all_surviving
                                    checks+=1
                            row['literal_mask_checks']=checks
                            row['literal_minimality_match']=ok
                            if not ok:errors.append(('cut_exclusion_minimality_mismatch',label,sub,target))
                    elif cut.cuts or cut.footprints:errors.append(('partial_cut_exposure',label,sub))
                    cut_rows.append(row)
            if oracle.status in CONFLICTS:
                repair=certified_repair_analysis(binding,w,pin,q,decl,total_work_units=CAP,shared=True,indexed=True,completeness_mode='partition')
                assert not repair.execution_permitted and not repair.write_permitted and not repair.hkb_support
                result=repair.result
                diagnostic_rows.append(dict(kind='repair_hypothesis',case=label,scope=s,subject=sub,oracle=oracle.status,status=repair.status,
                    reason=repair.reason,complete=repair.complete,work=repair.work,invariant=() if result is None else result.invariant,
                    alternatives=() if result is None else result.alternatives))
            elif oracle.status=='unknown':
                evidence=plan_nested_evidence(w,q,binding=binding,catalog=cat,pin=pin,laws=decl,total_work_units=CAP,mode='projected_shared_frontier')
                assert not evidence.execution_permitted and not evidence.write_permitted and not evidence.hkb_support_qualified
                invalid=[z for z in evidence.questions if z.object is not None or z.epistemic_status!='unknown_missing_slot' or w.lookup(s,z.subject,z.predicate)]
                if invalid:errors.append(('missing_question_not_actual_absence',label,sub))
                diagnostic_rows.append(dict(kind='evidence_obligation',case=label,scope=s,subject=sub,oracle=oracle.status,status=evidence.status,
                    reason=evidence.reason,complete=evidence.complete_frontier,work=evidence.work_units,questions=len(evidence.questions),routes=len(evidence.routes)))
            assert w.version==before
    evaluate(cases)
    # Actual source diagnostics on hidden heads remain absent; original
    # benchmark.audit then constructs author-defined immutable variants.
    audit_cases,checks=collect_audit(core,bench,split,laws);evaluate(audit_cases)
    return dict(reference_commit='8cfbb195f8884e46a73074b7478d3adc4c03ca13',pinned_files=pins,n=len(rows),
      rows=rows,cut_rows=cut_rows,diagnostics=diagnostic_rows,errors=errors,
      summary=dict(source=dict(Counter(r.get('status',r.get('reason')) for r in rows)),
                   complete_requests=sum(r.get('complete',0) for r in rows),literal_matches=sum(r.get('matched_requests',0) for r in rows),
                   baseline_independent_candidates=sum(r.get('baseline_independent_candidates',0) for r in rows),
                   cuts=dict(Counter(r['status'] for r in cut_rows)),
                   literal_cuts=sum(r.get('literal_match',False) for r in cut_rows),
                   cut_count=sum(r.get('cuts',0) for r in cut_rows),literal_cut_mask_checks=sum(r.get('literal_mask_checks',0) for r in cut_rows),
                   diagnostics=dict(Counter(r['kind']+':'+r['status'] for r in diagnostic_rows)),upstream_restored=checks['restored_snapshot']))

def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    r=run(a.reference);Path(a.out).write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');print(r['summary']);print('errors',len(r['errors']),r['errors'][:3])
if __name__=='__main__':main()
