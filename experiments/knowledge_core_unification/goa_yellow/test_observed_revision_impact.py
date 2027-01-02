import os,unittest,random
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .canonical_map_admission import issue_canonical_map_lease,CanonicalAdmissionBudget,CanonicalMapLease
from .observed_conjunctive import PatternIntent,PatternVariable,PatternAtom
from .observed_revision_impact import ImpactDemand,ImpactBudget,compare_admitted_revision
from .test_observed_conjunctive import fixture


def admit(b,w):
    z=issue_canonical_map_lease(b,w,owner='caller',generation=w.version,limits=CanonicalAdmissionBudget())
    assert z.status=='issued',z.reason
    return z

def repin(p,w):return replace(p,generation=w.version,scope_version=w.scope_versions[p.context])

def oracle(old,new,demands):
    # Separate independent authoritative raw field inventory, not producer
    # merge nor local current graph; for small test only.
    deltas={};impact=[]
    for i,d in enumerate(demands):
        p=d.old;v={x.name:x for x in p.variables};sel=dict(zip(v,d.selected)) if d.selected is not None else None
        roles=tuple(dict.fromkeys(a.role for a in p.atoms if old.schema.get(a.role)!=new.schema.get(a.role)))
        changed_entities=tuple(dict.fromkeys(x for var in p.variables for x in var.subjects if old.entities.get(x)!=new.entities.get(x)))
        valid=all(new.entities.get(x)==var.kind for var in p.variables for x in var.subjects) and all(a.role in new.schema and (new.schema[a.role].domain,new.schema[a.role].target)==(v[a.left].kind,v[a.right].kind) for a in p.atoms)
        keys=tuple(dict.fromkeys((p.context,x,a.role) for a in p.atoms for x in ((sel[a.left],) if sel is not None else v[a.left].subjects)))
        changed=[]
        for k in keys:
            a={f.key:vars(f).copy() for f in old.facts if (f.scope,f.subject,f.role)==k};b={f.key:vars(f).copy() for f in new.facts if (f.scope,f.subject,f.role)==k}
            if a==b and old.schema.get(k[2])==new.schema.get(k[2]):continue
            changed.append(k)
            if k in deltas:continue
            before=sorted(a.keys()-b.keys());after=sorted(b.keys()-a.keys());mod=sorted(x for x in a.keys()&b.keys() if a[x]!=b[x]);src=sorted(x for x in mod if a[x]['source']!=b[x]['source'])
            def state(rows,r):
                if r is None:return 'undeclared_role'
                if not rows:return 'open_world_missing'
                vals={f['obj'] for f in rows.values()}
                return 'functional_conflict' if len(vals)>1 and r.functional else 'observed_multi_branch' if len(vals)>1 else 'observed'
            deltas[k]=(state(a,old.schema.get(k[2])),state(b,new.schema.get(k[2])),tuple(before),tuple(after),tuple(mod),tuple(src))
        status='new_demand_not_well_typed' if not valid else 'raw_dependency_changed' if changed or roles or changed_entities else 'raw_dependencies_unchanged'
        impact.append((i,status,tuple(changed),roles,changed_entities))
    return deltas,tuple(impact)

class TestObservedRevisionImpact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def compare(self,w,z,demands,la=None,lb=None):
        b=self.b;la=la or admit(b,w).lease;lb=lb or admit(b,z).lease
        want_deltas,want_impact=oracle(w,z,demands)
        for method in ('indexed_union','owner_merge'):
            a=compare_admitted_revision(b,w,z,la,lb,demands,budget=10000000,method=method)
            self.assertEqual(a.status,'qualified_impact',a.reason)
            self.assertEqual({(d.context,d.subject,d.role):(d.old_status,d.new_status,d.removed,d.added,d.modified,d.source_changed) for d in a.deltas},want_deltas)
            self.assertEqual(tuple(tuple(vars(x).values()) for x in a.demands),want_impact)
            self.assertFalse(a.current_answer_reused or a.current_proof_verified or a.execution_permitted or a.write_permitted or a.global_fact_completeness)
            for cap in (0,1,100,a.work_units-1,a.work_units):
                q=compare_admitted_revision(b,w,z,la,lb,demands,budget=cap,method=method)
                self.assertLessEqual(q.work_units,cap)
                if cap==a.work_units:self.assertEqual(q,a)
                else:self.assertEqual(q.status,'deferred');self.assertFalse(q.deltas or q.demands)
        return la,lb
    def test_exact_random_revisions(self):
        c=self.c
        for i,k in enumerate(('triangle','filtered','conflict','missing','repeated','self','skew_square','path')*4):
            w,p=fixture(c,98141+i,5,k,bool(i%2));rng=random.Random(i+615)
            rows=rng.sample(list(w.facts),min(3,len(w.facts)))
            mods=[replace(f,source=f.source+'new') for f in rows[::2]]
            for f in rows[1::2]:
                if i%2:mods.append(replace(f,scope='foreign' if f.scope=='scope' else 'scope'))
            z=w.revise(retract=tuple(f.key for f in rows),add=tuple(mods))
            q=repin(p,z);selected=tuple(v.subjects[-1] for v in p.variables)
            self.compare(w,z,(ImpactDemand(p,q),ImpactDemand(p,q,selected)))
    def test_schema_membership_conflict_and_equal_content(self):
        c=self.c;b=self.b;w,p=fixture(c,1234,4,'triangle')
        role=w.roles[0];z=c.Map(w.entities,tuple(replace(r,functional=not r.functional) if r is role else r for r in w.roles),w.facts)
        self.compare(w,z,(ImpactDemand(p,repin(p,z)),))
        # Same content, different actual instance is allowed only with its own
        # explicit lease; no hash-only shortcut.
        z=c.Map.load(w.dump());la,lb=self.compare(w,z,(ImpactDemand(p,repin(p,z)),))
        bad=compare_admitted_revision(b,w,z,la,la,(ImpactDemand(p,repin(p,z)),),budget=1000000);self.assertEqual(bad.status,'refused')
        # Add unused declared entity first, then change its type (no facts).
        e=dict(w.entities);e['unused']=p.variables[0].kind;w=c.Map(e,w.roles,w.facts)
        p=replace(repin(p,w),variables=(replace(p.variables[0],subjects=p.variables[0].subjects+('unused',)),)+p.variables[1:]);e['unused']='other'
        z=c.Map(e,w.roles,w.facts);self.compare(w,z,(ImpactDemand(p,repin(p,z)),ImpactDemand(p,repin(p,z),tuple(v.subjects[0] for v in p.variables))))
    def test_caps_and_pins(self):
        c=self.c;b=self.b;w,p=fixture(c,4242,4,'triangle');r=w.facts[0];z=w.revise(retract=(r.key,),add=(replace(r,source='new'),));q=repin(p,z);d=ImpactDemand(p,q);a=admit(b,w).lease;e=admit(b,z).lease
        for lim in (ImpactBudget(max_slots=0),ImpactBudget(max_rows_per_slot=0),ImpactBudget(max_changes=0)):
            if lim.max_changes==0 and r.scope!=p.context:continue
            q0=compare_admitted_revision(b,w,z,a,e,(d,),budget=1000000,limits=lim);self.assertEqual(q0.status,'deferred');self.assertFalse(q0.demands or q0.deltas)
        q0=compare_admitted_revision(b,w,z,a,e,(d,),budget=1000000,limits=ImpactBudget(max_owner_records=0),method='owner_merge');self.assertEqual(q0.status,'deferred')
        for oldlease,newlease,dd in ((a,a,d),(replace(a),e,d),(a,e,ImpactDemand(p,replace(q,scope_version='0'*64))),(a,e,ImpactDemand(replace(p,owner='foreign'),replace(q,owner='foreign')))):
            r=compare_admitted_revision(b,w,z,oldlease,newlease,(dd,),budget=1000000);self.assertEqual(r.status,'refused');self.assertFalse(r.demands or r.deltas)
        with self.assertRaises(ValueError):ImpactDemand(p,replace(q,strict_singleton=not q.strict_singleton))
        with self.assertRaises(ValueError):ImpactDemand(p,q,('unknown',)*len(p.variables))
        # Foreign scope not admitted even same canonical Map content.
        zz=replace(q,context='foreign');pp=replace(p,context='foreign');r=compare_admitted_revision(b,w,z,a,e,(ImpactDemand(pp,zz),),budget=1000000);self.assertEqual(r.status,'refused')
