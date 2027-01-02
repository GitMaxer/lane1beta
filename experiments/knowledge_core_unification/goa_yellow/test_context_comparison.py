import os,random,unittest
from dataclasses import replace
from unittest.mock import patch
from . import context_comparison as module
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .extraction import EdgeRef
from .context_comparison import (ScopeRoleConstraint,ScopeReadSpec,ContextComparisonIntent,
    ContextComparisonBudget,ContextSlotResult,ContextPairComparison,read_context_comparison)

def fixture(c,seed,nsubjects=6,nroles=4,nscopes=3,kind='heterogeneous'):
    rng=random.Random(seed)
    entities={f'v{j}':'V' for j in range(16)};entities['anchor']='S';roles=[];facts=[];names=[];menus=[]
    for j in range(nroles):
        roles.append(c.Role(f'r{j}','S' if j%3!=1 or kind=='uniform' else 'T','V',j%3!=2))
    for k in range(nsubjects):entities[f's{k}']='S' if k%2==0 or kind=='uniform' else 'T'
    for k in range(nscopes):
        scope=f'context-{k}';names.append(scope);constraints=[]
        facts.append(c.Fact(f'anchor-{k}',scope,'anchor','r0','v0','anchor-source'))
        for j,r in enumerate(roles):
            if kind=='unequal' and (k+j)%4==3:continue
            source='g0' if kind in ('heterogeneous','missing_conflict','unequal') and j%2==0 else None
            obj='v0' if kind in ('heterogeneous','unequal') and j%4==3 else None
            if kind=='unequal' and j==0 and k%2:source='g1'
            constraints.append(ScopeRoleConstraint(r.name,source,obj))
            for s in range(nsubjects):
                subject=f's{s}'
                if entities[subject]!=r.domain:continue
                if kind in ('heterogeneous','missing_conflict','unequal') and (s+j+k)%5==4:continue
                if kind in ('agreement','source_only'):value=f'v{(s+j)%5}'
                elif kind=='different':value=f'v{(s+j+k)%5}'
                else:value=f'v{(s+j+k+rng.randrange(2))%5}'
                source_group=f'g{k%2}' if kind=='source_only' else 'g0' if kind in ('agreement','different','uniform','plain') or (s+j+k)%3!=1 else 'g1'
                facts.append(c.Fact(f'f{k}_{j}_{s}',scope,subject,r.name,value,source_group))
                if kind in ('heterogeneous','missing_conflict') and (s+j+k)%7==0:
                    other=f'v{(int(value[1:])+1)%5}';facts.append(c.Fact(f'g{k}_{j}_{s}',scope,subject,r.name,other,'g1'))
                elif not r.functional and (s+j)%3==0:
                    other=f'v{(int(value[1:])+1)%5}';facts.append(c.Fact(f'g{k}_{j}_{s}',scope,subject,r.name,other,source_group))
        menus.append(tuple(constraints))
    w=c.Map(entities,tuple(roles),tuple(facts));specs=tuple(ScopeReadSpec(s,w.scope_versions[s],m) for s,m in zip(names,menus))
    return w,ContextComparisonIntent('caller-owner',w.version,tuple(f's{k}' for k in range(nsubjects)),specs)

def oracle_slot(w,spec,subject,constraint):
    actual=w.scope_versions.get(spec.context)
    def empty(status,current,qualified=False):return ContextSlotResult(spec.context,spec.scope_version,subject,constraint,status,(),(),(),(),qualified,current)
    if actual is None:return empty('scope_unobserved',False)
    if actual!=spec.scope_version:return empty('stale_scope',False)
    if w.entities.get(subject)is None:return empty('unknown_subject',True)
    role=w.schema.get(constraint.role)
    if role is None:return empty('unknown_role',True)
    if w.entities[subject]!=role.domain:return empty('role_domain_mismatch',True,True)
    raw=w.lookup(spec.context,subject,constraint.role)
    refs=tuple(EdgeRef(r.key,r.subject,r.role,r.obj,r.scope,r.source,w.version,1,'observation',role.functional,spec.scope_version) for r in raw)
    all_values={r.obj for r in raw};sources=tuple(sorted({r.source for r in raw}))
    match=[r for r in raw if constraint.source_group is None or r.source==constraint.source_group]
    subset=[r for r in match if constraint.object is None or r.obj==constraint.object]
    if role.functional and len(all_values)>1:status='conflict'
    elif not raw:status='missing'
    elif not match:status='source_absent'
    elif not subset:status='object_absent'
    else:status='observed'
    values=tuple(sorted({r.obj for r in subset})) if status=='observed' else ()
    selected=tuple(sorted({r.source for r in subset})) if status=='observed' else ()
    return ContextSlotResult(spec.context,spec.scope_version,subject,constraint,status,values,selected,sources,refs,True,True)

def oracle_pair(a,b):
    if not a.qualified or not b.qualified:return ContextPairComparison(a.context,b.context,'comparison_incomplete')
    if a.status=='conflict' or b.status=='conflict':return ContextPairComparison(a.context,b.context,'conflict_present')
    if a.status!='observed' or b.status!='observed':return ContextPairComparison(a.context,b.context,'unresolved_observations')
    x=set(a.values);y=set(b.values);same=x==y;sources=set(a.selected_source_groups)==set(b.selected_source_groups)
    return ContextPairComparison(a.context,b.context,'observed_values_agree' if same else 'observed_values_differ',
        tuple(sorted(x&y)),tuple(sorted(x-y)),tuple(sorted(y-x)),sources,same and not sources)

def check_actual(w,intent,r,allow_partial=False):
    specs={s.context:s for s in intent.scopes}
    got={ (x.context,x.subject,x.constraint):x for x in r.slots}
    for key,x in got.items():
        spec=specs[x.context];assert x.constraint in spec.constraints and x.subject in intent.subjects
        truth=oracle_slot(w,spec,x.subject,x.constraint)
        if x.qualified or x.status!='slot_unqualified':assert x==truth,(x,truth)
        elif not allow_partial:raise AssertionError('unqualified slot in full result')
    for cmp in r.comparisons:
        requested=[]
        for x in cmp.entries:
            spec=specs[x.context]
            if cmp.constraint not in spec.constraints:assert x.status=='not_requested' and not x.current_edges
            else:
                assert x==got[x.context,x.subject,x.constraint]
                requested.append(x)
        assert tuple(oracle_pair(a,b) for j,a in enumerate(requested) for b in requested[j+1:])==cmp.pairs
    assert not r.identity_inferred and not r.temporal_order_inferred and not r.cross_scope_truth and not r.execution_permitted and not r.write_permitted

class TestContextComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def read(self,w,i,method='scope_union',cap=1000000,limits=ContextComparisonBudget()):
        return read_context_comparison(self.b,w,i,budget=cap,method=method,limits=limits)
    def test_exact_oracle_and_control_parity(self):
        for kind in ('heterogeneous','uniform','plain','agreement','source_only','different','missing_conflict','unequal'):
            w,i=fixture(self.c,93490,6,6,4,kind)
            a=self.read(w,i);b=self.read(w,i,'role_batch');d=self.read(w,i,'per_slot');e=self.read(w,i,'scope_union_reserved')
            for r in (a,b,d,e):
                self.assertTrue(r.complete_all_slots,(kind,r.reason));self.assertTrue(r.comparison_complete)
                check_actual(w,i,r)
            self.assertEqual(a.slots,b.slots);self.assertEqual(a.slots,d.slots)
            self.assertEqual(a.comparisons,b.comparisons);self.assertEqual(a.comparisons,d.comparisons);self.assertEqual(a.comparisons,e.comparisons)
    def test_source_only_revision_and_stale_scope(self):
        w,i=fixture(self.c,93490,4,3,2,'agreement')
        row=w.lookup('context-1','s0','r0')[0]
        x=w.revise(retract=(row.key,),add=(replace(row,source='new-group'),))
        stale=replace(i,generation=x.version)
        a=self.read(x,stale)
        self.assertFalse(a.complete_all_slots or a.all_requested_scope_pins_current)
        self.assertEqual(a.scope_statuses[1].status,'stale_scope')
        self.assertEqual(a.scope_statuses[1].current_scope_version,x.scope_versions['context-1'])
        self.assertTrue(all(s.status=='stale_scope' for s in a.slots if s.context=='context-1'))
        self.assertTrue(all(s.qualified for s in a.slots if s.context=='context-0'))
        current=replace(stale,scopes=tuple(replace(s,scope_version=x.scope_versions[s.context]) for s in stale.scopes))
        r=self.read(x,current);check_actual(x,current,r)
        target=next(z for z in r.comparisons if z.subject=='s0' and z.constraint.role=='r0')
        self.assertEqual(target.pairs[0].status,'observed_values_agree')
        self.assertTrue(target.pairs[0].source_only_difference)
        self.assertFalse(target.pairs[0].source_groups_equal)
    def test_missing_conflict_never_disagreement(self):
        w,i=fixture(self.c,93490,6,4,4,'missing_conflict');r=self.read(w,i)
        count=0
        for cmp in r.comparisons:
            by={x.context:x for x in cmp.entries}
            for p in cmp.pairs:
                if by[p.left_context].status!='observed' or by[p.right_context].status!='observed':
                    count+=1;self.assertNotEqual(p.status,'observed_values_differ')
                    self.assertFalse(p.common_values or p.left_only or p.right_only)
        self.assertGreater(count,0)
    def test_unequal_menus_unknown_role_and_schema_revision(self):
        w,i=fixture(self.c,93490,6,6,4,'unequal')
        a=self.read(w,i)
        self.assertTrue(any(x.status=='not_requested' for cmp in a.comparisons for x in cmp.entries))
        self.assertTrue(any(cmp.constraint.role=='r0' and any(x.status=='not_requested' for x in cmp.entries) for cmp in a.comparisons))
        extra=replace(i.scopes[0],constraints=i.scopes[0].constraints+(ScopeRoleConstraint('unknown_role'),))
        b=self.read(w,replace(i,scopes=(extra,)+i.scopes[1:]))
        self.assertFalse(b.complete_all_slots);self.assertTrue(any(x.status=='unknown_role' for x in b.slots))
        # Global schema change changes every existing scope version.
        roles=tuple(replace(r,functional=not r.functional) if r.name=='r0' else r for r in w.roles)
        x=self.c.Map(dict(w.entities),roles,w.facts)
        self.assertEqual(self.read(x,i).status,'refused')
        r=self.read(x,replace(i,generation=x.version))
        self.assertTrue(all(s.status=='stale_scope' for s in r.scope_statuses))
        self.assertFalse(r.complete_all_slots)
    def test_unobserved_scope_and_unknown_subject(self):
        w,i=fixture(self.c,93490)
        absent=ScopeReadSpec('not-current-scope','',i.scopes[0].constraints)
        r=self.read(w,replace(i,subjects=i.subjects+('unknown-subject',),scopes=i.scopes+(absent,)))
        self.assertFalse(r.complete_all_slots)
        self.assertTrue(any(x.status=='scope_unobserved' for x in r.slots))
        self.assertTrue(any(x.status=='unknown_subject' for x in r.slots))
        check_actual(w,replace(i,subjects=i.subjects+('unknown-subject',),scopes=i.scopes+(absent,)),r)
    def test_caps_and_partial_scope_never_complete(self):
        w,i=fixture(self.c,93490,6,6,4)
        full=self.read(w,i)
        for cap in (0,1,16,64,1000,full.work_units-1):
            r=self.read(w,i,cap=cap);self.assertLessEqual(r.work_units,cap)
            self.assertFalse(r.complete_all_slots and r.comparison_complete)
            if r.slots:check_actual(w,i,r,allow_partial=True)
        r=self.read(w,i,limits=ContextComparisonBudget(max_pairs=0))
        self.assertFalse(r.comparison_complete);self.assertTrue(r.omitted_comparison_keys)
        r=self.read(w,i,limits=ContextComparisonBudget(max_rows_per_slot=0))
        self.assertFalse(r.complete_all_slots);self.assertTrue(any(s.status=='slot_unqualified' for s in r.slots))

    def test_forged_missing_observation_refused(self):
        w,i=fixture(self.c,93490,6,4,3,'missing_conflict');orig=module._materialize
        def tamper(*args):
            r=orig(*args)
            if r.status=='missing':return replace(r,status='observed',values=('invented',))
            return r
        with patch.object(module,'_materialize',tamper):r=self.read(w,i)
        self.assertEqual(r.status,'refused');self.assertFalse(r.comparisons or r.slots)
    def test_forged_pair_disagreement_refused(self):
        w,i=fixture(self.c,93490,6,4,3,'missing_conflict');orig=module._pair
        def tamper(a,b,m):
            r=orig(a,b,m)
            if r.status=='unresolved_observations':return replace(r,status='observed_values_differ')
            return r
        with patch.object(module,'_pair',tamper):r=self.read(w,i)
        self.assertEqual(r.status,'refused');self.assertFalse(r.comparisons)

if __name__=='__main__':unittest.main()
