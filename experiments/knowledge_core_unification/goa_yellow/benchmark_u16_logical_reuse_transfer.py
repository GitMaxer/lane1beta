"""Actual original U16 complete conditional closure policy transfer.
Reuses existing exact 62-blob original query capture unchanged. No synthetic
replacement, HKB state budget/GOA logical cost ratio or hidden-label tuning.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from dataclasses import replace
import json
from .benchmark_upstream_u16_transfer import (load_reference,collect,collect_audit,PIN,OWNER,CB)
from .hkb_direct import bind_hkb_read,direct_hkb_read,DirectBudget
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .logical_orchestration import LogicalTask,orchestrate,FlatCertificate
from .cognitive_menu import dispatch,LogicalReuseIntent
CAPS=(16,128,256,384,512,1024,4096)
METHODS=('public_logical','public_reuse','explicit_flat')
def literal_flat(w,laws,scope,sub,head):
    """Independent literal fact-table union and functional conflict oracle.
    Valid only the original authored flat grammar, never recursive extension.
    Source independence remains actual upstream API, not this oracle.
    """
    assert all(l.head==head for l in laws) and not ({r for l in laws for r in l.path}&{l.head for l in laws})
    conflict=set()
    def slot(s,r):
        vals={f.obj for f in w.lookup(scope,s,r)}
        if w.schema[r].functional and len(vals)>1:conflict.add((s,r));return set()
        return vals
    direct=slot(sub,head);derived=set()
    if not conflict:
        for l in laws:
            w.check(l,sub)
            assert all(w.scope_versions.get(key)==pin for key,pin in l.fit_versions)
            if l.guard and l.guard[1] not in slot(sub,l.guard[0]):continue
            front={sub}
            for role in l.path:front={x for s in front for x in slot(s,role)}
            derived.update(front)
    both=direct|derived
    if w.schema[head].functional and len(both)>1:conflict.add((sub,head))
    if conflict:return ('conflict',()),tuple(sorted(conflict))
    vals=tuple((x,'observed' if x in direct else 'conditional') for x in sorted(both))
    return ('unknown' if not vals else 'fact' if not derived-direct else 'conditional_derived',vals),()
def arm(b,w,laws,scope,q,cap,method,expect,conflicts):
    # Actual fresh bounded caller issuance per arm, no precomputed receipt
    # or unbounded pin helper on tiny grants. Charge failed cap conservatively.
    try:pin,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope,budget=replace(CB,max_work_units=min(CB.max_work_units,cap)))
    except ValueError as e:return {'status':'pin_deferred','reason':str(e),'operator':'none','qualified':False,'values':(),'pin_work':cap,'read_work':0,'work':cap,'_primary':None}
    assert pc<=cap;task=LogicalTask(pin,laws,q)
    if method=='explicit_flat':
        r=orchestrate(b,w,task,budget=cap-pc,policy='explicit_flat')
    else:
        intent=task if method=='public_logical' else LogicalReuseIntent(task)
        envelope=dispatch(w,intent,budget=cap-pc,hkb_binding=b)
        assert not envelope.execution_permitted and envelope.charged<=cap-pc
        r=envelope.result
        assert r is not None and envelope.charged==r.work and (envelope.status,envelope.reason)==(r.status,r.reason)
    assert r.work+pc<=cap and not r.execution_permitted and not r.write_permitted and r.diagnostic is None
    if r.primary_qualified:
        assert (r.status,r.values)==expect,(method,expect,r.status,r.values,r.reason)
        assert isinstance(r.primary,FlatCertificate) and r.primary.independent_set_checked and r.primary.verification.ok and r.primary.verification.independently_closed and r.primary.extraction.complete
        assert r.primary.conflict_slots==conflicts,(method,conflicts,r.primary.conflict_slots)
    else:assert r.primary is None and r.values==()
    return {'status':r.status,'reason':r.reason,'operator':r.operator,'qualified':r.primary_qualified,'values':r.values,'pin_work':pc,'read_work':r.work,'work':pc+r.work,'_primary':r.primary}
def compare_cert(x,y):
    # Exact current declaration/slot/proof parity, permit distinct properly
    # charged selection accounting. Both independent verifier receipts current.
    assert x.plan==y.plan and x.extraction==y.extraction and x.verification==y.verification and x.proof==y.proof and x.values==y.values and x.conflict_slots==y.conflict_slots
    assert x.selection.selection_digest==y.selection.selection_digest and x.selection.law_digest==y.selection.law_digest and x.selection.declarations==y.selection.declarations and x.selection.dependency_roles==y.selection.dependency_roles
def evaluate(b,cases,rows):
    for label,w,laws,scope,sub,oracle_budget,oracle in cases:
        before=w.version;head=laws[0].head;q=Query(sub,head)
        direct=direct_hkb_read(b,w,laws,scope,sub,DirectBudget(max_states_per_law=oracle_budget),owner=OWNER,generation=before,expected_scope_version=w.scope_versions.get(scope,''))
        equal=direct.answer==oracle if direct.answer is not None else oracle.status=='deferred' and direct.status=='deferred'
        assert equal
        item={'index':len(rows),'case':label,'scope':scope,'subject':sub,'oracle_status':oracle.status,'oracle_values':oracle.values,'oracle_budget':oracle_budget,'direct_equal':equal,'direct_status':direct.status,'direct_oracle_independence':tuple((t.status,t.independent) for t in oracle.traces),'observed':tuple(sorted({f.obj for f in w.lookup(scope,sub,head)}))}
        if oracle.status=='deferred':
            item['comparison']='upstream_deferred_budget_not_equated';rows.append(item);continue
        expect,conflicts=literal_flat(w,laws,scope,sub,head);item['literal_conditional_closure']=expect;item['literal_conflicts']=conflicts
        item['trials']={}
        for cap in CAPS:
            ar={m:arm(b,w,laws,scope,q,cap,m,expect,conflicts) for m in METHODS}
            for m in METHODS[1:]:
                x,y=ar['public_logical'],ar[m]
                if x['qualified'] and y['qualified']:compare_cert(x['_primary'],y['_primary'])
            for r in ar.values():r.pop('_primary')
            assert w.version==before
            item['trials'][str(cap)]=ar
        rows.append(item)

def summarize(rows):
    comparable=[r for r in rows if 'trials' in r]
    out={}
    for cap in CAPS:
        cs=str(cap);stats={}
        for m in METHODS:
            z=[r['trials'][cs][m] for r in comparable]
            stats[m]={'qualified':sum(x['qualified'] for x in z),'work':sum(x['work'] for x in z),'pin_work':sum(x['pin_work'] for x in z),'read_work':sum(x['read_work'] for x in z),'status_counts':dict(Counter(x['status'] for x in z)),'operator_counts':dict(Counter(x['operator'] for x in z)),'qualified_status_counts':dict(Counter(x['status'] for x in z if x['qualified']))}
        delta={}
        for m in METHODS[1:]:
            a='public_logical';g=defaultdict(lambda:[0,0]);base_only=candidate_only=common=0
            for r in comparable:
                x,y=r['trials'][cs][a],r['trials'][cs][m]
                base_only+=int(x['qualified'] and not y['qualified']);candidate_only+=int(y['qualified'] and not x['qualified']);common+=int(x['qualified'] and y['qualified'])
                for k in ('case:'+r['case'],'oracle:'+r['oracle_status'],'scope:'+r['scope']):
                    g[k][0]+=int(x['qualified']);g[k][1]+=int(y['qualified'])
            delta[m]={'paired_complete_certificate':common,'baseline_only':base_only,'candidate_only':candidate_only,'subgroup_coverage_regressions':{k:v for k,v in g.items() if v[1]<v[0]}}
        stats['comparison']=delta;out[cs]=stats
    return out

def run(root):
    core,tests,bench,worlds,pins=load_reference(root)
    cases,split,learnt=collect(core,tests,bench,worlds);b=bind_hkb_read(core.read);rows=[]
    evaluate(b,cases,rows)
    # Reveal actual author held labels only AFTER every policy/cap predicted.
    truth={f.subject:f.obj for f in split.hidden}
    held_scores={}
    for cap in CAPS:
        held_scores[str(cap)]={}
        for m in METHODS:
            z=[r['trials'][str(cap)][m] for r in rows if r['case']=='benchmark:held']
            y=[r for r in rows if r['case']=='benchmark:held']
            held_scores[str(cap)][m]={'count':len(z),'qualified':sum(x['qualified'] for x in z),'exact_hidden_truth':sum(x['qualified'] and tuple(v for v,_ in x['values'])==(truth[row['subject']],) for x,row in zip(z,y))}
    audit,checks=collect_audit(core,bench,split,learnt);evaluate(b,audit,rows)
    assert len(rows)==918 and len(truth)==100 and checks['restored_snapshot']
    top=[r for r in rows if 'trials' in r];diffs=[]
    for r in top:
        z=r['trials'][str(CAPS[-1])]['public_logical']
        vals=tuple(v for v,_ in z['values'])
        if r['oracle_values'] and tuple(sorted(r['oracle_values']))!=vals or r['oracle_status']=='unknown' and vals:diffs.append({'index':r['index'],'case':r['case'],'upstream_status':r['oracle_status'],'upstream_values':r['oracle_values'],'observed':r['observed'],'closure_status':z['status'],'closure_values':z['values']})
    return {'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'reference_commit':PIN,'source_files_pinned':pins,'fixture_rows':len(rows),'direct_equal':sum(r['direct_equal'] for r in rows),'comparable_rows':len(top),'excluded_upstream_deferred':len(rows)-len(top),'oracle_counts':dict(Counter(r['oracle_status'] for r in rows)),'caps':CAPS,'upstream_audit_restored':checks['restored_snapshot'],'held_hidden_after_all_predictions':held_scores,'semantic_distinctions':diffs,'summary':summarize(rows),'scope':'original author U16 fixtures, actual direct Answer separate from complete conditional closure, exact current pooled logical budget includes fresh caller pin, no model/native or hidden label fitting','rows':rows}
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--output',required=True);a=p.parse_args();d=run(a.reference);Path(a.output).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in d.items() if k!='rows'},ensure_ascii=False,indent=2))
