"""Independent transfer audit: actual U16 published fixtures and oracle.
Only external fixture repository input; no embedded upstream source or facts.
No production writes, generated replacements, native runs or geometry claims.
"""
import argparse,json,hashlib,importlib,importlib.util,sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from .hkb_direct import bind_hkb_read,direct_hkb_read,DirectBudget
from .law_catalog import caller_catalog_pin,CatalogBudget
from .proofs import Query
from .nested_reasoning import nested_reason,NestedBudget
from .nested_closure_verifier import verify_nested_closure
from .recursive_reasoning import recursive_reason,RecursiveBudget,verify_recursive
from .logical_orchestration import LogicalTask,orchestrate
from .extraction import ExtractionBudget

OWNER='u16-external-fixture-audit'
PIN='8cfbb195f8884e46a73074b7478d3adc4c03ca13'
CB=CatalogBudget();NB=NestedBudget(max_work_units=100000);RB=RecursiveBudget(max_work_units=100000)
VB=ExtractionBudget(max_work_units=100000,max_lookups=1000,max_rows=2048,max_edges=1024,max_nodes=1024,max_role_checks=4096,max_roles=32)
CAP=100000

def load_reference(root):
    root=Path(root).resolve()
    pins=json.loads(Path(__file__).with_name('U16_TRANSFER_SOURCE_PINS.json').read_text())
    if pins['commit']!=PIN:raise ValueError('wrong external fixture manifest')
    for row in pins['files']:
        raw=(root/row['p']).read_bytes();sha=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        if sha!=row['sha']:raise ValueError('wrong external fixture blob: '+row['p'])
    sys.path.insert(0,str(root))
    # GOA package already under experiments namespace: attach actual external
    # package directory solely to import original benchmark modules.
    exp=importlib.import_module('experiments')
    if str(root/'experiments') not in exp.__path__:exp.__path__.append(str(root/'experiments'))
    core=importlib.import_module('hkb.core')
    if Path(core.__file__).resolve()!=root/'hkb/core.py':raise ValueError('wrong upstream HKB module')
    spec=importlib.util.spec_from_file_location('u16_original_scope_tests',root/'tests/test_hkb.py')
    tests=importlib.util.module_from_spec(spec);sys.modules[spec.name]=tests;spec.loader.exec_module(tests)
    bench=importlib.import_module('experiments.benchmark');worlds=importlib.import_module('experiments.worlds')
    for module,path in ((bench,'experiments/benchmark.py'),(worlds,'experiments/worlds.py')):
        if Path(module.__file__).resolve()!=root/path:raise ValueError('wrong external benchmark module')
    return core,tests,bench,worlds,len(pins['files'])

def collect(core,tests,bench,worlds):
    cases=[]
    def record(label):
        def read(w,l,s,sub,*a,**kw):
            ans=core.read(w,l,s,sub,*a,**kw)
            cases.append((label,w,tuple(l),s,sub,kw.get('budget',256),ans))
            return ans
        return read
    # Original published bundle; query inventory from JSON, no rewritten data.
    for q in tests.BUNDLE['queries']:
        record('chess_bundle')(tests.W,(tests.RULE,),q['scope'],q['subject'])
    # Execute original unmodified ScopeTests methods. Observer returns exact
    # real HKB Answer and only records originally executed arguments.
    names=('test_source_regression','test_learning_sources_cannot_confirm','test_dependent_mismatch',
           'test_missing_path','test_multiple_independent_witnesses','test_conflicting_head_and_premise',
           'test_membership_is_open','test_set_paths_and_budget','test_two_laws')
    for name in names:
        with patch.object(tests,'read',record('scope:'+name)):
            getattr(tests.ScopeTests(name),name)()
    # Original minimum published benchmark size, first declared seed (also
    # author's GeometryTests setup). No fitted parameters or fixture labels
    # changed. Held inventory enumerated exactly as original test_geometry.
    split=worlds.generate(bench.SIZES[0],bench.SEEDS[0])
    laws=tuple(x.law for x in bench.learn(split,bench.SEEDS[0]))
    if any(x is None for x in laws):raise ValueError('actual upstream learning refused')
    for scope in list(split.vocab)[2:]:
        for subject in split.vocab[scope]:record('benchmark:held')(split.visible,laws,scope,subject)
    return cases,split,laws

def collect_audit(core,bench,split,laws):
    cases=[]
    def record(w,l,s,sub,*a,**kw):
        ans=core.read(w,l,s,sub,*a,**kw)
        cases.append(('benchmark:audit',w,tuple(l),s,sub,kw.get('budget',256),ans))
        return ans
    # Execute upstream original benchmark.audit; capture every actual read
    # from its unchanged author-defined perturbations/recovery panels.
    with patch.object(bench,'read',record):
        checks,_=bench.audit(split,laws)
    n=len(split.hidden);audit_labels=('clean','bad_law','bad_head','bad_mode','missing_guard','missing_head','shared_source','restored')
    if len(cases)!=n*len(audit_labels):raise ValueError('upstream audit call inventory changed')
    for i in range(len(cases)):
        _,*rest=cases[i];cases[i]=('benchmark:'+audit_labels[i//n],*rest)
    return cases,checks

def run(root):
    core,tests,bench,worlds,pins=load_reference(root)
    cases,split,learnt=collect(core,tests,bench,worlds);binding=bind_hkb_read(core.read)
    rows=[]
    def evaluate(cases):
        for label,w,laws,scope,sub,oracle_budget,oracle in cases:
            before=w.version;head=laws[0].head;q=Query(sub,head)
            direct=direct_hkb_read(binding,w,laws,scope,sub,DirectBudget(max_states_per_law=oracle_budget),owner=OWNER,
                generation=before,expected_scope_version=w.scope_versions.get(scope,''))
            # Exact upstream status/traces preserved when materialized. Upstream
            # partial deferred answer intentionally isn't returned by GOA facade.
            if direct.answer is not None:
                direct_equal=direct.answer==oracle
            else:direct_equal=oracle.status=='deferred' and direct.status=='deferred'
            item=dict(case=label,scope=scope,subject=sub,oracle_budget=oracle_budget,oracle_status=oracle.status,oracle_values=oracle.values,
                oracle_independence=tuple((t.status,t.independent) for t in oracle.traces),direct_status=direct.status,direct_equal=direct_equal)
            # Upstream deferred budget does not define comparable GOA logical work.
            if oracle.status=='deferred':
                item['comparison']='upstream_deferred_budget_not_equated';rows.append(item);continue
            pin,cost=caller_catalog_pin(binding,w,laws,owner=OWNER,context=scope,budget=CB)
            task=LogicalTask(pin,laws,q)
            primary=orchestrate(binding,w,task,budget=CAP)
            nested=nested_reason(w,q,laws,owner=OWNER,context=scope,expected_generation=before,expected_scope_version=w.scope_versions.get(scope,''),budget=NB,shared_prefix=True)
            nv=verify_nested_closure(w,nested,laws,owner=OWNER,total_budget=CAP,verification_budget=VB,closure_budget=NB,method='trie') if nested.complete else None
            recur=recursive_reason(binding,w,pin,q,laws,budget=RB,catalog_budget=CB)
            rv=verify_recursive(binding,w,laws,recur,pin=pin,query=q,budget=RB,catalog_budget=CB,completeness=True,completeness_mode='closure') if recur.complete else None
            assert not any((primary.execution_permitted,nested.execution_permitted,recur.execution_permitted))
            assert w.version==before
            observed=tuple(sorted({f.obj for f in w.lookup(scope,sub,head)}))
            def verdict(status,values,verified):
                vals=tuple(sorted(set(values)))
                if not verified:return 'refused_or_unqualified'
                if oracle.values and vals==tuple(sorted(oracle.values)):return 'endpoint_match'
                if not oracle.values and not vals:return 'empty_match'
                if oracle.status=='unknown' and status=='fact' and vals and set(vals)<=set(observed):return 'direct_observed_fact_vs_law_unknown'
                if oracle.values and not vals:return 'conservative_empty'
                return 'semantic_difference'
            pv=tuple(v for v,_ in primary.values);nvls=tuple(v.object for v in nested.values);rvals=tuple(v for v,_ in recur.values)
            item.update(observed=observed,primary=dict(status=primary.status,reason=primary.reason,operator=primary.operator,values=primary.values,qualified=primary.primary_qualified,work=primary.work,
                        verdict=verdict(primary.status,pv,primary.primary_qualified)),nested=dict(status=nested.status,reason=nested.reason,verification_reason=None if nv is None else nv.reason,values=nvls,verified=bool(nv and nv.ok),work=nested.work,
                        verdict=verdict(nested.status,nvls,bool(nv and nv.ok))),recursive=dict(status=recur.status,reason=recur.reason,verification_reason=None if rv is None else rv.reason,values=rvals,verified=bool(rv and rv.ok),work=recur.work,
                        verdict=verdict(recur.status,rvals,bool(rv and rv.ok))))
            rows.append(item)
    evaluate(cases)
    # First reveal author hidden labels ONLY after all held predictions.
    truth={f.subject:f.obj for f in split.hidden}
    for row in rows:
        if row['case']=='benchmark:held':
            row['held_truth_match']=tuple(v for v,_ in row['primary']['values'])==(truth[row['subject']],)
    audit_cases,checks=collect_audit(core,bench,split,learnt)
    evaluate(audit_cases)
    return dict(reference_commit=PIN,source_files_pinned=pins,fixture_rows=len(rows),actual_upstream_learnt_laws=[dict(key=l.key,path=l.path,head=l.head,guard=l.guard,fit_versions=l.fit_versions,sources=l.sources) for l in learnt],
       group_counts=dict(Counter(r['case'] for r in rows)),oracle_counts=dict(Counter(r['oracle_status'] for r in rows)),
       direct_equal=sum(r['direct_equal'] for r in rows),
       verdicts={k:dict(Counter(r[k]['verdict'] for r in rows if k in r)) for k in ('primary','nested','recursive')},
       held_truth_match=sum(r.get('held_truth_match',False) for r in rows),held_count=len(truth),upstream_audit_restored=checks['restored_snapshot'],
       rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    result=run(a.reference);Path(a.out).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='rows'})
if __name__=='__main__':main()
