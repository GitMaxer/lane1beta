"""External U16 authored current observed-scope transfer, no new geometry/data.

Original pinned author tests are executed unchanged only to capture their
actual immutable Map inputs. No inference answers are evaluated or reused.
GOA reads only explicit original subject names/roles and raw observed slots.
"""
import argparse,json,hashlib,importlib,importlib.util,sys
from pathlib import Path
from collections import Counter
from dataclasses import replace
from statistics import median
from unittest.mock import patch
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .context_comparison import (ContextComparisonIntent,ScopeReadSpec,ScopeRoleConstraint,ContextComparisonBudget,read_context_comparison)
from .context_comparison_groups import ContextPairRequest,read_context_comparison_groups,read_context_requested_pairs
from .test_context_comparison import oracle_slot,oracle_pair,check_actual
from .benchmark_context_comparison_groups import actual_inventory,validate_groups,validate_pairs,strong_bytes

PIN='8cfbb195f8884e46a73074b7478d3adc4c03ca13'
OWNER='u16-authored-observed-scope-transfer'

def verify_pins(root,pinfile):
    manifest=json.loads(Path(pinfile).read_text())
    if manifest['commit']!=PIN or len(manifest['files'])!=62:raise ValueError('wrong external U16 reference manifest')
    seen=set()
    for row in manifest['files']:
        p=(root/row['p']).resolve()
        if root not in p.parents or row['p'] in seen:raise ValueError('unauthorized/duplicate external manifest path')
        seen.add(row['p']);raw=p.read_bytes()
        digest=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        if digest!=row['sha']:raise ValueError('external original source changed: '+row['p'])
    return len(seen)

def load_reference(root,pinfile):
    root=Path(root).resolve();pins=verify_pins(root,pinfile);sys.dont_write_bytecode=True
    sys.path.insert(0,str(root))
    exp=importlib.import_module('experiments')
    if str(root/'experiments') not in exp.__path__:exp.__path__.append(str(root/'experiments'))
    core=importlib.import_module('hkb.core');bench=importlib.import_module('experiments.benchmark');worlds=importlib.import_module('experiments.worlds')
    for module,path in ((core,'hkb/core.py'),(bench,'experiments/benchmark.py'),(worlds,'experiments/worlds.py')):
        if Path(module.__file__).resolve()!=root/path:raise ValueError('wrong authored module')
    if hashlib.sha256((root/'hkb/core.py').read_bytes()).hexdigest()!=PINNED_CORE_SHA256:raise ValueError('wrong actual HKB core')
    spec=importlib.util.spec_from_file_location('u16_original_context_transfer_tests',root/'tests/test_hkb.py')
    tests=importlib.util.module_from_spec(spec);sys.modules[spec.name]=tests;spec.loader.exec_module(tests)
    return core,tests,bench,worlds,pins

def collect_reference(core,tests,bench):
    maps={};invocations=Counter()
    def remember(label,w,family):
        if type(w)is not core.Map:raise ValueError('non-authored Map input')
        entry=maps.setdefault(w.version,dict(world=w,labels=[],family=family))
        if label not in entry['labels']:entry['labels'].append(label)
        invocations[label]+=1
    def recorder(original,label,family):
        def read(w,*a,**kw):
            remember(label,w,family)
            return original(w,*a,**kw)
        return read
    remember('chess:published_bundle',tests.W,'chess')
    names=('test_source_regression','test_learning_sources_cannot_confirm','test_dependent_mismatch',
           'test_missing_path','test_multiple_independent_witnesses','test_conflicting_head_and_premise',
           'test_membership_is_open','test_set_paths_and_budget','test_two_laws')
    for name in names:
        with patch.object(tests,'read',recorder(tests.read,'chess:'+name,'chess')):
            getattr(tests.ScopeTests(name),name)()
    # Execute exact authored setup/tests. Their own Chart/law operations only
    # create original test inputs; no chart coordinates consumed by GOA.
    tests.GeometryTests.setUpClass();visible=tests.GeometryTests.world
    remember('geometry:original_visible',visible,'geometry')
    names=('test_guard_clash','test_independent_veto','test_law_invalidation','test_invalidation','test_ambiguity_vocabulary_limit')
    for name in names:
        from contextlib import ExitStack
        with ExitStack() as stack:
            for fn in ('read','discover','qualified_read','alternatives'):
                stack.enter_context(patch.object(tests,fn,recorder(getattr(tests,fn),'geometry:'+name,'geometry')))
            getattr(tests.GeometryTests(name),name)()
    # Original benchmark.audit exactly as authored; observe actual query Maps,
    # never use its answer/hidden truth to construct GOA slot queries.
    split=tests.GeometryTests.split;laws=tests.GeometryTests.laws;count=len(split.hidden);calls=0
    labels=('clean','bad_law','bad_head','bad_mode','missing_guard','missing_head','shared_source','restored')
    original=bench.read
    audit_base=None
    def audit_read(w,*args,**kwargs):
        nonlocal calls,audit_base
        if calls>=len(labels)*count:raise ValueError('author audit invocation inventory changed')
        if calls==0:audit_base=w
        remember('audit:'+labels[calls//count],w,'audit');calls+=1
        return original(w,*args,**kwargs)
    with patch.object(bench,'read',audit_read):bench.audit(split,laws)
    if calls!=len(labels)*count or audit_base is None:raise ValueError('author audit invocation inventory changed')
    return maps,invocations,visible,audit_base,split.vocab

def changed_subjects(before,after):
    keys=set(before.records)|set(after.records);changed=set()
    for k in keys:
        a,b=before.records.get(k),after.records.get(k)
        if a!=b:
            if a is not None:changed.add(a.subject)
            if b is not None:changed.add(b.subject)
    return changed

def scope_specs(w,scopes,constraints,pin_world=None):
    anchor=w if pin_world is None else pin_world
    return tuple(ScopeReadSpec(s,anchor.scope_versions.get(s,''),constraints) for s in scopes)

def build_panels(tests,maps,visible,audit_base,vocab):
    panels=[];all_names=tuple(n for subjects in vocab.values() for n in subjects)
    chess_names=tuple(tests.BUNDLE['queries'][0]['vocabulary'])
    chess_scopes=tuple(q['scope'] for q in tests.BUNDLE['queries']);original_sources={}
    for role in tests.W.roles:
        sources=tuple(sorted({f.source for f in tests.W.facts if f.role==role.name}))
        if len(sources)!=1:raise ValueError('author chess source vocabulary changed')
        original_sources[role.name]=sources[0]
    def add(family,label,w,subjects,scopes,constraints,pin_world=None):
        specs=scope_specs(w,scopes,constraints,pin_world)
        panels.append(dict(family=family,label=label,world=w,intent=ContextComparisonIntent(OWNER,w.version,subjects,specs)))
    for version,row in maps.items():
        w=row['world'];family=row['family'];label='+'.join(row['labels'])
        constraints=tuple(ScopeRoleConstraint(r.name) for r in w.roles)
        if family=='chess':
            scopes=tuple(s for s in chess_scopes if s in w.scope_versions)
            add('chess',label+':all_roles',w,chess_names,scopes,constraints)
            source_constraints=[]
            for role in w.roles:
                src=original_sources.get(role.name)
                if src is None:
                    # Additional actual author test_two_laws role source.
                    srcs=tuple(sorted({f.source for f in w.facts if f.role==role.name}))
                    if len(srcs)!=1:raise ValueError('ambiguous actual added role source')
                    src=srcs[0]
                source_constraints.append(ScopeRoleConstraint(role.name,src))
            add('chess_filters',label+':authored_sources',w,chess_names,scopes,tuple(source_constraints))
            if version==tests.W.version:add('chess_absent',label+':published_absent_scope',w,chess_names,chess_scopes,constraints)
            elif any(w.scope_versions.get(s)!=tests.W.scope_versions.get(s) for s in scopes):
                add('chess_stale',label+':original_scope_pins',w,chess_names,scopes,constraints,tests.W)
            continue
        anchor=visible if family=='geometry' else audit_base
        scopes=tuple(vocab)
        if version in (visible.version,audit_base.version):
            subjects=all_names
        else:
            changed=changed_subjects(anchor,w)
            anchors={names[0] for names in vocab.values()}
            subjects=tuple(s for s in all_names if s in changed or s in anchors)
            if not changed<=set(all_names):raise ValueError('author variant includes subject outside original vocabulary')
        for j in range(0,len(subjects),32):
            batch=subjects[j:j+32]
            add(family,label+f':vocab_batch_{j//32}',w,batch,scopes,constraints)
        if version not in (visible.version,audit_base.version) and any(w.scope_versions.get(s)!=anchor.scope_versions.get(s) for s in scopes):
            # Old authored scope pins on explicitly current actual Map version:
            # no fabricated revised facts, no temporal inference.
            add(family+'_stale',label+':old_scope_pins',w,subjects[:32],scopes,constraints,anchor)
    return panels

def source_only_variant_counts(maps,chess,visible,audit_base):
    out=[]
    for version,row in maps.items():
        w=row['world'];baseline=chess if row['family']=='chess' else visible if row['family']=='geometry' else audit_base
        if version==baseline.version:continue
        count=0;values_diff=0;keys=set(baseline.records)&set(w.records)
        for k in keys:
            a,b=baseline.records[k],w.records[k]
            if (a.scope,a.subject,a.role,a.obj)==(b.scope,b.subject,b.role,b.obj) and a.source!=b.source:count+=1
            if (a.scope,a.subject,a.role)==(b.scope,b.subject,b.role) and a.obj!=b.obj:values_diff+=1
        out.append(dict(labels=row['labels'],family=row['family'],same_key_proposition_changed_source=count,
                        same_key_slot_changed_object=values_diff))
    return out

def run(root,pinfile):
    core,tests,bench,worlds,pins=load_reference(root,pinfile)
    maps,author_calls,visible,audit_base,vocab=collect_reference(core,tests,bench)
    verify_pins(Path(root).resolve(),pinfile);binding=bind_hkb_read(core.read)
    panels=build_panels(tests,maps,visible,audit_base,vocab)
    caps=(2048,8192,32768,131072,1000000);methods=('full_union','full_role','groups','groups_all','groups_subset','direct_subset')
    limits=ContextComparisonBudget(max_scopes=8,max_subjects=32,max_roles_per_scope=8,max_requested_slots=2048,max_pairs=4096,
                                   max_comparison_entries=4096,max_total_rows=8192)
    rows=[];coverage={};slot_oracles=pair_oracles=qualified_checks=pair_checks=group_members=0
    for case in panels:
        family,label,w,i=case['family'],case['label'],case['world'],case['intent']
        before=w.version;truth,keys,members,by=actual_inventory(w,i);slot_oracles+=len(truth)
        expected_pairs={key:tuple(oracle_pair(by[a,key[0],key[1]],by[b,key[0],key[1]]) for j,a in enumerate(members[key]) for b in members[key][j+1:]) for key in keys}
        count=sum(len(x) for x in expected_pairs.values());pair_oracles+=count
        requests=tuple(ContextPairRequest(key[0],key[1],members[key][-1],members[key][0]) for key in keys if len(members[key])>1)[:4]
        subset=tuple((r.subject,r.constraint,r.left_context,r.right_context) for r in requests)
        all_pairs=tuple((key[0],key[1],a,b) for key in keys for j,a in enumerate(members[key]) for b in members[key][j+1:])
        c=coverage.setdefault(family,dict(panels=0,slots=Counter(),pairs=Counter(),source_only_pairs=0))
        c['panels']+=1;c['slots'].update(x.status for x in truth)
        c['pairs'].update(p.status for ps in expected_pairs.values() for p in ps)
        c['source_only_pairs']+=sum(p.source_only_difference for ps in expected_pairs.values() for p in ps)
        for cap in caps:
            for method in methods:
                if method.startswith('full_'):
                    r=read_context_comparison(binding,w,i,budget=cap,method='scope_union' if method=='full_union' else 'role_batch',limits=limits)
                    good=r.comparison_complete
                    check_actual(w,i,r,allow_partial=True);pair_checks+=sum(len(x.pairs) for x in r.comparisons)
                    if good:
                        # Under a cap a structurally complete comparison may
                        # include explicit unqualified slots; only exact full
                        # oracle equality is counted for transfer qualification.
                        exact_slots=r.slots==truth
                        if exact_slots:assert { (x.subject,x.constraint):x.pairs for x in r.comparisons}==expected_pairs
                    else:exact_slots=False
                    expanded=sum(len(x.pairs) for x in r.comparisons);groups_ok=False
                else:
                    fn=read_context_requested_pairs if method=='direct_subset' else read_context_comparison_groups
                    r=fn(binding,w,i,budget=cap,limits=limits,expand_all=method=='groups_all',
                         pair_requests=requests if method.endswith('_subset') else None)
                    groups_ok=r.groups_independently_verified;good=groups_ok if method=='groups' else r.expansion_complete
                    exact_slots=r.slots==truth;expanded=r.expanded_pair_count
                    current_by={(x.context,x.subject,x.constraint):x for x in r.slots}
                    if groups_ok:
                        validate_groups(r,keys,members,current_by,i)
                        group_members+=sum(len(c.contexts) for g in r.groups for c in g.classes)
                    if r.expansion_complete:
                        validate_pairs(r.expanded_blocks,all_pairs if method=='groups_all' else subset,current_by)
                        pair_checks+=expanded
                assert r.work_units<=cap and not r.identity_inferred and not r.cross_scope_truth and not r.temporal_order_inferred and not r.execution_permitted and not r.write_permitted
                # Independently confirm every emitted qualified slot even when
                # the full oracle inventory cannot be emitted within the cap.
                for s in r.slots:
                    expected=by[s.context,s.subject,s.constraint]
                    if s.qualified or s.status!='slot_unqualified':assert s==expected
                    qualified_checks+=int(s.qualified)
                assert w.version==before
                if cap==1000000:assert good and exact_slots,(family,label,method,r.reason)
                raw=packed=0
                if cap==1000000 and good:raw,packed=strong_bytes(r,method)
                rows.append(dict(family=family,label=label,version=before,cap=cap,method=method,complete=int(good and exact_slots),
                    output_complete=int(good),groups=int(groups_ok),work=r.work_units,potential_pairs=count,expanded=expanded,
                    qualified_slots=sum(s.qualified for s in r.slots),raw_bytes=raw,zlib9_bytes=packed))
    # Explicit stale generation controls using original actual variant Maps.
    stale_controls=0
    for family,anchor in (('chess',tests.W),('geometry',visible),('audit',audit_base)):
        case=next(p for p in panels if p['family']==family and p['world'].version!=anchor.version)
        stale=replace(case['intent'],generation=anchor.version)
        r=read_context_comparison(binding,case['world'],stale,budget=1000000)
        g=read_context_comparison_groups(binding,case['world'],stale,budget=1000000)
        assert r.status=='refused' and not r.slots and not g.groups and not g.slots
        stale_controls+=2
    summary=[]
    for family in (*coverage,'ALL'):
        for cap in caps:
            for method in methods:
                sub=[r for r in rows if r['cap']==cap and r['method']==method and (family=='ALL' or r['family']==family)]
                if not sub:continue
                good=[r for r in sub if r['complete']]
                summary.append(dict(family=family,cap=cap,method=method,attempts=len(sub),complete=len(good),output_complete=sum(r['output_complete'] for r in sub),
                    median_work=median(r['work'] for r in sub),median_qualified_work=median(r['work'] for r in good) if good else None,
                    expanded=sum(r['expanded'] for r in sub),qualified_slots=sum(r['qualified_slots'] for r in sub),raw_bytes=sum(r['raw_bytes'] for r in good),zlib9_bytes=sum(r['zlib9_bytes'] for r in good)))
    intersections={f'{a}|{b}':len(set(vocab[a])&set(vocab[b])) for j,a in enumerate(vocab) for b in tuple(vocab)[j+1:]}
    for c in coverage.values():c['slots']=dict(c['slots']);c['pairs']=dict(c['pairs'])
    # Source-pin actual GOA operator snapshot used for this transfer as well.
    operator_sha={name:hashlib.sha256(Path(importlib.import_module(__package__+'.'+name).__file__).read_bytes()).hexdigest()
                  for name in ('hkb_direct','extraction','context_comparison','context_comparison_groups')}
    report=dict(reference_commit=PIN,source_files_pinned=pins,hkb_core_sha256=PINNED_CORE_SHA256,
                authored_distinct_maps=len(maps),author_map_labels={v:dict(family=r['family'],labels=r['labels']) for v,r in maps.items()},
                author_capture_calls=dict(author_calls),actual_panel_count=len(panels),independent_actual_slot_oracles=slot_oracles,
                independent_actual_pair_oracles=pair_oracles,same_total_trials=len(rows),stale_generation_controls=stale_controls,
                actual_qualified_slot_checks=qualified_checks,actual_pair_checks=pair_checks,actual_group_member_checks=group_members,
                goa_operator_source_sha256=operator_sha,
                geometry_scope_named_subject_intersections=intersections,coverage=coverage,
                authored_input_revision_differences=source_only_variant_counts(maps,tests.W,visible,audit_base),wrong_definitive=0,summary=summary)
    verify_pins(Path(root).resolve(),pinfile)
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--pins',required=True);p.add_argument('--json',required=True);a=p.parse_args()
    result=run(a.reference,a.pins);Path(a.json).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('summary','author_map_labels','authored_input_revision_differences')},ensure_ascii=False,indent=2))
    print(json.dumps([r for r in result['summary'] if r['family']=='ALL' and r['cap']==1000000],indent=2))
if __name__=='__main__':main()
