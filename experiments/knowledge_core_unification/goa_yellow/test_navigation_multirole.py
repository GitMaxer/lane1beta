import os,random,math,unittest
from dataclasses import replace
from unittest.mock import patch
from . import navigation_multirole as multirole_module
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .extraction import GraphRequest,NavigationBatch,NavigationSeed,_vector
from .navigation_read import NavigationIntent
from .navigation_screen import read_screened_navigation
from .navigation_multirole import MultiRoleNavigationIntent,RoleReadConstraint,MultiRoleBudget,read_multirole_navigation

def fixture(c,seed,n=8,nroles=4,ncandidates=64,kind='heterogeneous'):
    rng=random.Random(seed);q=_vector(tuple(rng.gauss(0,1) for _ in range(64)))
    def rotated(a):
        u=tuple(rng.gauss(0,1) for _ in q);d=math.fsum(x*y for x,y in zip(u,q));v=_vector(tuple(x-d*y for x,y in zip(u,q)))
        return tuple(a*x+math.sqrt(1-a*a)*y for x,y in zip(q,v))
    entities={f'v{j}':'V' for j in range(16)};roles=[];constraints=[];facts=[];candidates=[]
    for j in range(nroles):
        domain='S' if kind=='uniform' or j%3!=1 else 'T'
        role=f'r{j}';functional=j%4!=3
        roles.append(c.Role(role,domain,'V',functional))
        source='source-a' if kind!='plain' and j%3==0 else None
        obj='v0' if kind!='plain' and j%4==2 else None
        constraints.append(RoleReadConstraint(role,source,obj))
    for k in range(ncandidates):
        sub=f's{k}';typ='S' if kind=='uniform' or k%2==0 else 'T';entities[sub]=typ
        zone=2 if kind=='zones' and k>=n and k%2==1 else 1
        vec=q if k<n and (kind=='ties' or k%3==0) else rotated(.99 if k<n else rng.uniform(-.6,.4))
        candidates.append(NavigationSeed(sub,zone,vec))
        for j,r in enumerate(roles):
            if typ!=r.domain:continue
            if (k+j)%7==6:continue # actual missing slot
            value=f'v{(k+j)%5}';g='source-a' if (k+j)%3!=1 else 'source-b'
            facts.append(c.Fact(f'f{k}_{j}', 'scope',sub,r.name,value,g))
            if k==0 and j==0 or not r.functional and (k+j)%3==0:
                facts.append(c.Fact(f'g{k}_{j}','scope',sub,r.name,f'v{((k+j)%5+1)%5}','source-b'))
    rng.shuffle(candidates)
    w=c.Map(entities,tuple(roles),tuple(facts));req=GraphRequest('orange-owner',w.version,'scope',tuple(r.name for r in roles),
         cue=q,min_score=.94,active_zones=(1,),expected_scope_version=w.scope_versions['scope'])
    intent=MultiRoleNavigationIntent(req,tuple(constraints),max_candidates=256,max_seeds=16)
    return w,intent,NavigationBatch(req.owner,w.version,req.context,tuple(candidates))

def single_intent(intent,constraint):
    return NavigationIntent(replace(intent.request,roles=(constraint.role,)),source_group=constraint.source_group,
                            object=constraint.object,max_candidates=intent.max_candidates,max_seeds=intent.max_seeds)

def signature(r):
    return r.status,r.reason,r.alternatives,r.selected_batch_complete,r.invariant_values,r.identity_verified,r.execution_permitted

class TestMultiRole(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def read(self,w,i,n,method='union',cap=1000000,limits=MultiRoleBudget()):
        return read_multirole_navigation(self.b,w,i,n,budget=cap,method=method,limits=limits)
    def test_exact_repeated_public_parity(self):
        for kind in ('heterogeneous','uniform','plain','ties','zones'):
            w,i,n=fixture(self.c,93002,8,8,64,kind)
            a=self.read(w,i,n);b=self.read(w,i,n,'per_role')
            self.assertTrue(a.complete_all_roles,(kind,a.reason));self.assertTrue(b.complete_all_roles)
            self.assertEqual(a.role_reads,b.role_reads)
            self.assertEqual(tuple(r.constraint for r in a.role_reads),i.constraints)
            for role in a.role_reads:
                single=read_screened_navigation(self.b,w,single_intent(i,role.constraint),n,budget=1000000,method='exact')
                self.assertEqual(signature(role),signature(single.read),(kind,role.constraint))
                self.assertFalse(role.identity_verified or role.execution_permitted)
            self.assertFalse(a.identity_verified or a.execution_permitted or a.write_permitted)
    def test_conflict_source_domain_and_object_filters(self):
        w,i,n=fixture(self.c,93002,8,4,64)
        a=self.read(w,i,n)
        conflict=next(x for x in a.role_reads[0].alternatives if x.subject=='s0')
        self.assertEqual(conflict.status,'conflict');self.assertEqual(conflict.values,());self.assertEqual(len(conflict.observations),2)
        self.assertIn('s0',a.role_reads[1].role_domain_mismatch_subjects)
        mismatch=next(x for x in a.role_reads[1].alternatives if x.subject=='s0')
        self.assertEqual(mismatch.reason,'slot_not_closed');self.assertFalse(mismatch.observations)
        self.assertTrue(any(x.reason=='requested_object_not_observed' for x in a.role_reads[2].alternatives))
    def test_complete_geometry_required_oversized_ties(self):
        w,i,n=fixture(self.c,93002,8,4,64,'ties')
        a=self.read(w,replace(i,max_seeds=2),n)
        self.assertTrue(a.geometry_independently_verified);self.assertEqual(a.qualified_subjects,8)
        self.assertFalse(a.complete_geometry_batch or a.complete_all_roles or a.role_reads)
        a=self.read(w,replace(i,max_candidates=1),n)
        self.assertFalse(a.complete_geometry_batch or a.role_reads)
        duplicate=NavigationSeed('s0',1,i.request.cue)
        a=self.read(w,i,replace(n,candidates=n.candidates+(duplicate,)))
        self.assertTrue(a.complete_all_roles);self.assertEqual(a.qualified_subjects,8)
    def test_stale_wrong_scope_and_unknown_active_candidate(self):
        w,i,n=fixture(self.c,93002)
        x=w.revise(add=(self.c.Fact('later','other','s0','r0','v2','other-source'),))
        self.assertEqual(self.read(x,i,n).status,'refused')
        self.assertEqual(self.read(w,replace(i,request=replace(i.request,expected_scope_version='wrong')),n).status,'refused')
        self.assertEqual(self.read(w,i,replace(n,context='other')).status,'refused')
        unknown=NavigationSeed('unknown-subject',1,i.request.cue)
        a=self.read(w,i,replace(n,candidates=n.candidates+(unknown,)))
        self.assertFalse(a.complete_geometry_batch or a.role_reads)
    def test_role_omission_budget_and_metadata(self):
        w,i,n=fixture(self.c,93002,8,8)
        a=self.read(w,i,n,'per_role');self.assertTrue(a.complete_all_roles)
        for cap in (0,1,1000,a.geometry_work+a.independent_geometry_work+20,a.work_units-1):
            b=self.read(w,i,n,'per_role',cap)
            self.assertLessEqual(b.work_units,cap)
            self.assertEqual(set(b.omitted_roles)|{r.constraint.role for r in b.role_reads},set(i.request.roles))
            if b.omitted_roles:self.assertFalse(b.complete_all_roles)
        b=self.read(w,i,n,'union',limits=MultiRoleBudget(max_rows_per_role=1))
        self.assertFalse(b.complete_all_roles);self.assertTrue(b.omitted_roles)
        with self.assertRaises(ValueError):replace(i,constraints=i.constraints[:-1])

    def test_per_role_salvages_independently_closed_role_under_row_cap(self):
        w,i,n=fixture(self.c,93002,4,2,64,'uniform')
        # Retain exactly one observed r1 slot within qualified subjects.
        removed=tuple(f.key for f in w.facts if f.role=='r1' and f.subject in ('s1','s2','s3'))
        x=w.revise(retract=removed)
        i=replace(i,request=replace(i.request,generation=x.version,expected_scope_version=x.scope_versions['scope']))
        n=replace(n,generation=x.version)
        limits=MultiRoleBudget(max_rows_per_role=1)
        a=self.read(x,i,n,'per_role',limits=limits);b=self.read(x,i,n,'union',limits=limits)
        self.assertFalse(a.complete_all_roles or b.complete_all_roles)
        self.assertEqual(tuple(r.constraint.role for r in a.role_reads),('r1',))
        self.assertEqual(a.omitted_roles,('r0',))
        self.assertFalse(b.role_reads)
    def test_independent_projection_omission_refused(self):
        w,i,n=fixture(self.c,93002)
        original=multirole_module._materialize_role
        def omit(*args):
            r=original(*args);return replace(r,alternatives=r.alternatives[:-1])
        with patch.object(multirole_module,'_materialize_role',omit):
            a=self.read(w,i,n)
        self.assertEqual(a.status,'refused');self.assertFalse(a.role_reads or a.complete_all_roles)
        original_union=multirole_module._partition_union
        def omit_role(*args):
            e,s=original_union(*args);e[i.request.roles[0]]=[];s[i.request.roles[0]]=[];return e,s
        with patch.object(multirole_module,'_partition_union',omit_role):
            a=self.read(w,i,n)
        self.assertEqual(a.status,'refused');self.assertFalse(a.complete_all_roles)

if __name__=='__main__':unittest.main()
