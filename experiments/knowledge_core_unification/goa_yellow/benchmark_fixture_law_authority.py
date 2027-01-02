"""Controlled external U16 learner fixture with original issuance provenance.

Actual original author learn/discover executes under the external test
owner's preissued config, captures actual Selection/Law identity and
actual supported fit traces. GOA only verifies read-only fixture registry
and independently current actual fit evidence; no production credential.
"""
import argparse,json,sys
from pathlib import Path
from dataclasses import replace
from collections import Counter
from time import perf_counter
from .benchmark_u16_recurrent_transfer import load_reference
from .u16_fixture_issuer import ExternalFixtureIssuer
from .fixture_law_verify import verify_fixture_law
from .hkb_direct import bind_hkb_read
from .law_fit_audit import FitBudget

B=FitBudget(max_work_units=1000000,max_scope_rows=65536);CAP=1000000
def run(root,manifest):
    core,_,bench,tests,npins=load_reference(root,manifest);geo=sys.modules['hkb.geometry'];worlds=sys.modules['experiments.worlds'];binding=bind_hkb_read(core.read)
    errors=[];rows=[];cases=[];external_seconds=0.;pool=[]
    def owner(label):return ExternalFixtureIssuer(core,geo,bench,worlds,root,manifest,label)
    def verify(i,r,s,w,*,law=None,scope=None,subject=None,cap=CAP):
        return verify_fixture_law(binding,w,i.registry,r,s,s.law if law is None else law,total_work_units=cap,fit_budget=B,query_scope=scope,query_subject=subject)
    for size in bench.SIZES:
        for seed in bench.SEEDS:
            split=worlds.generate(size,seed);i=owner(f'fixture-author-{size}-{seed}');token=i.preissue(split,seed)
            start=perf_counter();receipts,selected=i.execute(token,split);external_seconds+=perf_counter()-start
            if len(receipts)!=len(worlds.FLAGS):errors.append((size,seed,'original_selection_count'))
            for rec,sel in zip(receipts,selected):
                w=split.visible;entry=i.registry.lookup(rec.issue_id);l=sel.law
                fit_subject=next(a for a in entry.manifest.training.names if w.lookup(entry.manifest.training.scope,a,l.guard[0])[0].obj==l.guard[1])
                held=next(f for f in split.hidden if w.lookup(f.scope,f.subject,l.guard[0])[0].obj==l.guard[1])
                a=verify(i,rec,sel,w);f=verify(i,rec,sel,w,scope=entry.manifest.training.scope,subject=fit_subject);u=verify(i,rec,sel,w,scope=held.scope,subject=held.subject)
                full=w.revise(add=split.hidden);v=verify(i,rec,sel,full,scope=held.scope,subject=held.subject)
                for label,result,expected in (('fit-only',a,None),('fit-query',f,'dependent_match'),('held-query',u,'inferred'),('held-observed',v,'supported')):
                    if result.status!='fixture_current_verified' or not result.active_original_issuance_verified or not result.actual_fit_witness_match or not result.current_fit_verified or result.production_authority or result.empirical_law_authority or result.independent_ranking_scores_verified or result.query_status!=expected:errors.append((size,seed,l.key,label,result.status,result.reason,result.query_status,expected))
                if not v.query_hkb_supported or u.query_hkb_supported or f.query_hkb_supported:errors.append((size,seed,l.key,'query_source_separation'))
                rows.append(dict(size=size,seed=seed,law=l.key,token=token.token_id,issue=rec.issue_id,external_fit_traces=rec.trace_count,external_training=rec.training_examples,external_validation=rec.validation_examples,scope_rows=sum(len(p.fact_ids) for p in (entry.manifest.training,entry.manifest.validation)),work=a.work,current_fit_work=a.audit_work,fit_query=f.query_status,held_hidden=u.query_status,held_revealed=v.query_status,query_visible_work=v.query_visible_work,origin=a.fixture_origin_verified,active=a.active_original_issuance_verified,authority=a.production_authority))
                if size==1000:pool.append((split,i,token,rec,sel))
    for j,(split,i,token,rec,sel) in enumerate(pool):
        w=split.visible;l=sel.law
        def case(name,r,s,nw=w,law=None,expected=False):
            x=verify(i,r,s,nw,law=law)
            ok=x.status=='fixture_current_verified'
            if ok!=expected or x.production_authority or x.empirical_law_authority:errors.append((j,name,x.status,x.reason,expected))
            cases.append(dict(i=j,law=l.key,case=name,accepted=ok,reason=x.reason,active=x.active_original_issuance_verified,work=x.work))
        case('original_fixture_receipt',rec,sel,expected=True)
        case('equal_receipt_copy',replace(rec),sel)
        case('equal_selection_copy',rec,replace(sel))
        case('equal_law_copy',rec,sel,law=replace(l))
        case('changed_numeric_ranking',rec,replace(sel,ranking=tuple((v*.8,p) for v,p in sel.ranking)))
        case('swapped_path',rec,sel,law=replace(l,path=l.path[::-1]))
        case('source_metadata_removed',rec,sel,law=replace(l,sources=()))
        case('fit_pins_removed',rec,sel,law=replace(l,fit_versions=()))
        # Same actual frozen object mutated reflectively cannot evade its
        # canonical issuance digest; restore original fixture immediately.
        ranking=sel.ranking
        try:
            object.__setattr__(sel,'ranking',tuple((v*.9,p) for v,p in ranking));case('same_identity_mutated_ranking',rec,sel)
        finally:object.__setattr__(sel,'ranking',ranking)
        row=w.records[token.manifests[0].training.fact_ids[0]]
        nw=w.revise(retract=(row.key,),add=(replace(row,source='new-independent-group'),))
        case('same_value_source_change_stale',rec,sel,nw)
        repinned=replace(l,fit_versions=tuple((s,nw.scope_versions[s]) for s,_ in l.fit_versions));case('forged_repin',rec,replace(sel,law=repinned),nw,law=repinned)
        restored=nw.revise(retract=(row.key,),add=(row,));assert restored.version==w.version and restored is not w
        case('exact_ABA_restore_active',rec,sel,restored,expected=True)
        case('author_unrelated_held_scope_epoch',rec,sel,w.revise(add=split.hidden),expected=True)
        # New fixture owner with same public label/config/bytes, no shared
        # registry identity. Same-digest copy is not the original issuance.
        other=owner(i.issuer_id);t2=other.preissue(split,token.seed);r2,s2=other.execute(t2,split);k=tuple(x.law.key for x in s2).index(l.key)
        if r2[k]!=rec or s2[k]!=sel:errors.append((j,'same_public_digest_fixture_setup'))
        x=verify(other,rec,sel,w)
        if x.status!='refused':errors.append((j,'foreign_issuer_accepted'))
        cases.append(dict(i=j,law=l.key,case='same_digest_foreign_issuer',accepted=False,reason=x.reason,active=x.active_original_issuance_verified,work=x.work))
        case('foreign_equal_issued_receipt',r2[k],s2[k])
        i.revoke(rec);case('revoked_exact_ABA_restore',rec,sel,restored)
    return dict(rows=rows,variants=cases,summary=dict(commit='8cfbb195f8884e46a73074b7478d3adc4c03ca13',pinned_files=npins,origin='FIXTURE',errors=errors,actual_external_issuances=len(rows),actual_captured_fit_traces=sum(x['external_fit_traces'] for x in rows),current_verified=sum(x['active'] for x in rows),production_authority=sum(x['authority'] for x in rows),variants=len(cases),by_case={k:dict(n=sum(x['case']==k for x in cases),accepted=sum(x['case']==k and x['accepted'] for x in cases),reasons=dict(Counter(x['reason'] for x in cases if x['case']==k))) for k in sorted({x['case'] for x in cases})},current_query_statuses=dict(Counter(v for x in rows for v in (x['fit_query'],x['held_hidden'],x['held_revealed']))),work_by_size={str(size):sorted({x['work'] for x in rows if x['size']==size}) for size in bench.SIZES}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(a.reference,a.manifest);Path(a.out).write_text(json.dumps(d,ensure_ascii=False,indent=2));print(json.dumps(d['summary'],ensure_ascii=False,indent=2));assert not d['summary']['errors']
