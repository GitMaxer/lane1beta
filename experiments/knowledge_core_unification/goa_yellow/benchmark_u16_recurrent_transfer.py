"""Externally authored U16 journal/revision transfer; no upstream code/facts copied.

Execute pinned original ScopeTests/GeometryTests and original benchmark.audit
unchanged. Capture only actual reads/events. Compare recurrent path
hypotheses and current nested incremental verification across author-produced
Map generations, and stale/restored external cut receipts. No new ground
facts, no runtime/native simulation, no source modification.
"""
import argparse,json,hashlib,importlib,importlib.util,sys
from collections import defaultdict,Counter
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,select_laws_scan,issue_law_catalog,CatalogBudget
from .proofs import Query
from .nested_reasoning import nested_reason,NestedBudget
from .extraction import ExtractionBudget
from .hypothesis_refinement import refine,RefinementBudget
from .nested_revision_verify import verify_revision
from .nested_source_cuts import minimal_source_cuts,verify_minimal_cuts,CutBudget
from .nested_source_independence import IndependenceBudget

PIN='8cfbb195f8884e46a73074b7478d3adc4c03ca13';OWNER='u16-recurrent-author-transfer'
CAP=1000000;CAPS=(256,512,1024,2048,4096);CB=CatalogBudget(max_work_units=500000);NB=NestedBudget(max_work_units=500000,max_law_depth=16,max_slots=2048,max_rows=4096,max_edges=4096,max_nodes=2048,max_proof_nodes=4096,max_relation_states=65536,max_frontier=2048)
VB=ExtractionBudget(max_work_units=500000,max_nodes=2048,max_seeds=1,max_roles=128,max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=4096)
HB=RefinementBudget(max_work_units=CAP,max_slots=4096,max_rows=16384,max_states=262144,max_obligations=16384)
IB=IndependenceBudget(max_groups=1024,max_states_per_bucket=4096,max_states=65536,max_relation_states=8192,max_nodes=65536,max_head_groups=1024,max_witness_nodes=65536)
CUT=CutBudget(max_cut_size=1,max_groups=256)
def load_reference(root,manifest):
    root=Path(root).resolve();pins=json.loads(Path(manifest).read_text())
    if pins['commit']!=PIN:raise ValueError('wrong external fixture manifest')
    for row in pins['files']:
        raw=(root/row['p']).read_bytes();sha=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        if sha!=row['sha']:raise ValueError('wrong pinned upstream fixture blob: '+row['p'])
    sys.dont_write_bytecode=True;sys.path.insert(0,str(root))
    exp=importlib.import_module('experiments')
    if str(root/'experiments') not in exp.__path__:exp.__path__.append(str(root/'experiments'))
    core=importlib.import_module('hkb.core');journal=importlib.import_module('hkb.review');bench=importlib.import_module('experiments.benchmark')
    for mod,path in ((core,'hkb/core.py'),(journal,'hkb/review.py'),(bench,'experiments/benchmark.py')):
        if Path(mod.__file__).resolve()!=root/path:raise ValueError('wrong external module')
    spec=importlib.util.spec_from_file_location('goa_u16_authored_revision_tests',root/'tests/test_hkb.py');tests=importlib.util.module_from_spec(spec);sys.modules[spec.name]=tests;spec.loader.exec_module(tests)
    return core,journal,bench,tests,len(pins['files'])
def collect(core,journal,bench,tests):
    groups=defaultdict(list);audit=[]
    def record(label,out):
        def read(w,l,s,sub,*a,**kw):
            ans=core.read(w,l,s,sub,*a,**kw);out.append((label,w,tuple(l),s,sub,ans));return ans
        return read
    with patch.object(journal,'read',record('journal',groups['author_scope_journal'])):
        tests.ScopeTests('test_replay_and_journal').test_replay_and_journal()
    tests.GeometryTests.setUpClass() # original author size, seed and class
    for name in ('test_guard_clash','test_law_invalidation'):
        with patch.object(tests,'read',record(name,groups['author_'+name])):
            getattr(tests.GeometryTests(name),name)()
    # Capture original audit panels and original internal Journal recovery.
    with patch.object(bench,'read',record('audit',audit)),patch.object(journal,'read',record('journal',groups['author_benchmark_journal'])):
        author_checks,_=bench.audit(tests.GeometryTests.split,tuple(tests.GeometryTests.laws))
    n=len(tests.GeometryTests.split.hidden);labels=('clean','bad_law','bad_head','bad_mode','missing_guard','missing_head','shared_source','restored')
    if len(audit)!=n*len(labels):raise ValueError('author audit panel inventory changed')
    for j,item in enumerate(audit):
        _,w,l,s,sub,ans=item;groups[f'audit::{s}::{sub}'].append((labels[j//n],w,l,s,sub,ans))
    return groups,author_checks,n

def run(root,manifest):
    core,journal,bench,tests,npins=load_reference(root,manifest);episodes,author,n=collect(core,journal,bench,tests)
    binding=bind_hkb_read(core.read);errors=[];rows=[];cut_rows=[];pooled={cap:Counter() for cap in CAPS}
    for ep,steps in episodes.items():
        prev=None;handle=None;initial_handle=None;initial_pin=None;hist={cap:None for cap in CAPS};handles={cap:None for cap in CAPS}
        for t,(label,w,laws,scope,sub,oracle) in enumerate(steps):
            q=Query(sub,laws[0].head);p,pc=caller_catalog_pin(binding,w,laws,owner=OWNER,context=scope,budget=CB);sel=select_laws_scan(binding,w,laws,p,q.predicate,CB)
            common=pc+sel.work_units;before=w.version
            # Recurrent path scheduling hint only; every candidate independently
            # current exact raw enumeration and current ordered receipt replay.
            old=prev
            rr=refine(binding,w,laws,p,sel,q,budget=replace(HB,max_work_units=CAP-common),catalog_budget=CB,method='prior_cost',prior=old)
            canonical=refine(binding,w,laws,p,sel,q,budget=replace(HB,max_work_units=CAP-common),catalog_budget=CB,method='restart')
            if oracle.status=='stale_law':
                if rr.complete or rr.values or rr.candidates:errors.append((ep,t,'stale_law_not_refused'))
            elif oracle.status=='deferred':
                pass # upstream path-state cap is not GOA logical work
            elif not rr.complete or (rr.status,rr.values)!=(oracle.status,oracle.values) or (rr.status,rr.values)!=(canonical.status,canonical.values):
                errors.append((ep,t,'author_recurrent_oracle',rr.status,rr.values,oracle.status,oracle.values))
            if any(r.version!=w.version or r.scope_version!=w.scope_versions.get(scope,'') for c in rr.candidates for need in c.evidence for r in need.receipts):errors.append((ep,t,'stale_current_receipt'))
            prev=rr
            row=dict(episode=ep,t=t,label=label,generation=w.version,oracle=oracle.status,refine=rr.status,refine_complete=rr.complete,refine_work=rr.work+common,restart_work=canonical.work+common)
            if sel.complete:
                r=nested_reason(w,q,sel.materialize(binding),owner=OWNER,context=scope,expected_generation=w.version,expected_scope_version=w.scope_versions.get(scope,''),expected_law_digest=sel.law_digest,selection_digest=sel.selection_digest,budget=NB,shared_prefix=True)
                row['nested_status']=r.status;local_common=common+r.work
                kw=dict(total_work_units=CAP-local_common,verification_budget=VB,closure_budget=NB,catalog_budget=CB)
                a=verify_revision(binding,w,laws,p,sel,r,**kw,prior=handle);f=verify_revision(binding,w,laws,p,sel,r,**kw,method='full_trie',capture=False)
                if a.ok!=f.ok or (a.ok and a.values!=f.values):errors.append((ep,t,'incremental_full_parity',a.reason,f.reason))
                row.update(nested_verified=a.ok,prior=handle is not None,inc_work=a.work+local_common,full_work=f.work+local_common,reused=a.reused_states,dirty=a.dirty_states,changed=a.changed_slots)
                handle=a.handle
                if t==0 and a.ok:initial_handle=a.handle;initial_pin=p
                # Actual author ABA restore: old content-addressed snapshot
                # handle may be a scheduling structure only; exact current
                # verification must pass independently again.
                if label=='restored' and initial_handle is not None and p==initial_pin:
                    aba=verify_revision(binding,w,laws,p,sel,r,**kw,prior=initial_handle)
                    row['aba_current_verified']=aba.ok and aba.values==f.values
                    if not row['aba_current_verified']:errors.append((ep,t,'actual_ABA_requalification'))
            else:row['nested_status']='selection_refused';handle=None
            # Actual same-cap current requalification from the start of
            # each externally authored episode; no full-budget history leak.
            for cap in CAPS:
                counts=pooled[cap]
                if common>cap:
                    # Actual bounded caller pin/selection attempt; any
                    # inaccessible complete authority emits no result.
                    try:
                        pp,cc=caller_catalog_pin(binding,w,laws,owner=OWNER,context=scope,budget=replace(CB,max_work_units=cap))
                        ss=select_laws_scan(binding,w,laws,pp,q.predicate,replace(CB,max_work_units=cap-cc));spent=cc+ss.work_units
                        if ss.complete:errors.append((ep,t,cap,'preflight_cost_mismatch'))
                    except ValueError:spent=cap
                    for k in ('prior_work','restart_work','incremental_work','full_work'):counts[k]+=spent
                    hist[cap]=None;handles[cap]=None;continue
                args=dict(budget=replace(HB,max_work_units=cap-common),catalog_budget=CB)
                rp=refine(binding,w,laws,p,sel,q,**args,method='prior_cost',prior=hist[cap]);rc=refine(binding,w,laws,p,sel,q,**args,method='restart');hist[cap]=rp
                for m,r0 in (('prior',rp),('restart',rc)):
                    counts[m+'_work']+=common+r0.work;counts[m+'_complete']+=r0.complete
                    if r0.work+common>cap or (r0.complete and (r0.status,r0.values)!=(oracle.status,oracle.values)):errors.append((ep,t,cap,m,'bounded_oracle'))
                if not sel.complete:
                    counts['incremental_work']+=common;counts['full_work']+=common;handles[cap]=None;continue
                nr=nested_reason(w,q,sel.materialize(binding),owner=OWNER,context=scope,expected_generation=w.version,expected_scope_version=w.scope_versions.get(scope,''),expected_law_digest=sel.law_digest,selection_digest=sel.selection_digest,budget=replace(NB,max_work_units=min(NB.max_work_units,cap-common)),shared_prefix=True)
                spent=common+nr.work;args=dict(total_work_units=cap-spent,verification_budget=VB,closure_budget=NB,catalog_budget=CB)
                ir=verify_revision(binding,w,laws,p,sel,nr,**args,prior=handles[cap]);fr=verify_revision(binding,w,laws,p,sel,nr,**args,method='full_trie',capture=False);handles[cap]=ir.handle
                for m,r0 in (('incremental',ir),('full',fr)):
                    counts[m+'_work']+=spent+r0.work;counts[m+'_complete']+=r0.ok
                    if spent+r0.work>cap or (r0.ok and (not row.get('nested_verified') or r0.values!=f.values)):errors.append((ep,t,cap,m,'bounded_nested_parity'))
            if w.version!=before:errors.append((ep,t,'mutated_author_map'))
            rows.append(row)
    # Choose authored sparse perturbation targets first, then unchanged
    # controls (no invented observation data), issue clean bounded source cuts
    # and attempt external replay on every actual authored revision of same q.
    audit_eps=[(k,v) for k,v in episodes.items() if k.startswith('audit::')]
    chosen=sorted(audit_eps,key=lambda kv:(not any(x[-1].status not in ('supported',) for x in kv[1]),kv[0]))[:24]
    for ep,steps in chosen:
        label,w,laws,scope,sub,oracle=steps[0];q=Query(sub,laws[0].head)
        if oracle.status!='supported' or len(oracle.values)!=1:continue
        p,pc=caller_catalog_pin(binding,w,laws,owner=OWNER,context=scope,budget=CB);c=issue_law_catalog(binding,w,laws,p,CB)
        if c.catalog is None:continue
        base=minimal_source_cuts(w,q,target=oracle.values[0],binding=binding,catalog=c.catalog,pin=p,laws=laws,total_work_units=CAP-pc-c.work_units,catalog_budget=CB,nested_budget=NB,verification_budget=VB,independence_budget=IB,cut_budget=CUT)
        if not base.complete:cut_rows.append(dict(episode=ep,label='base',status=base.status,complete=False));continue
        for label,nw,nlaws,scope,sub,ans in steps:
            np,npc=caller_catalog_pin(binding,nw,nlaws,owner=OWNER,context=scope,budget=CB);nc=issue_law_catalog(binding,nw,nlaws,np,CB)
            if nc.catalog is None:cut_rows.append(dict(episode=ep,label=label,expected=False,actual=False,reason='catalog_refused'));continue
            v=verify_minimal_cuts(nw,q,base,binding=binding,catalog=nc.catalog,pin=np,laws=nlaws,total_work_units=CAP-npc-nc.work_units,catalog_budget=CB,nested_budget=NB,verification_budget=VB,independence_budget=IB,cut_budget=CUT)
            expected=np==p
            if v.ok!=expected:errors.append((ep,label,'external_cut_replay',v.reason,expected))
            cut_rows.append(dict(episode=ep,label=label,expected=expected,actual=v.ok,reason=v.reason,work=v.work,base_cut_count=len(base.cuts)))
    qualified=[r for r in rows if r.get('nested_verified')]
    warm=[r for r in qualified if r.get('prior')]
    return dict(rows=rows,cut_rows=cut_rows,summary=dict(commit=PIN,source_files_pinned=npins,episodes=len(episodes),author_audit_subjects=n,author_rows=len(rows),errors=errors,pooled={str(k):dict(v) for k,v in pooled.items()},oracle_status=dict(Counter(r['oracle'] for r in rows)),recurrent_complete=sum(r['refine_complete'] for r in rows),nested_verified=len(qualified),warm_nested=len(warm),reused=sum(r['reused']>0 for r in warm),warm_inc_work=sum(r['inc_work'] for r in warm),warm_full_work=sum(r['full_work'] for r in warm),aba_verified=sum(r.get('aba_current_verified',False) for r in rows),cut_receipt_attempts=len(cut_rows),cut_same_pin_accepted=sum(r.get('actual',False) for r in cut_rows),cut_different_pin_refused=sum(not r.get('actual',False) and not r.get('expected',False) for r in cut_rows if 'expected' in r),author_restored_snapshot=author['restored_snapshot'],author_restored_answers=author['restored_answers']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(a.reference,a.manifest);Path(a.out).write_text(json.dumps(d,ensure_ascii=False,indent=2));print(json.dumps(d['summary'],ensure_ascii=False,indent=2));assert not d['summary']['errors']
