import os,itertools,random,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from . import observed_conjunctive as mod
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent,PatternBudget,ObservedPattern,PatternSlot,read_observed_patterns

def fixture(c,seed,n=8,kind='triangle',strict=False):
    rng=random.Random(seed)
    topology={'path':(0,1,2,3),'triangle':(0,1,2,0),'square':(0,1,2,3,0),
              'skew_triangle':(0,1,2,0),'skew_square':(0,1,2,3,0),'repeated':(0,1,2,0),'self':(0,0,1,0),
              'functional':(0,1,2,0),'filtered':(0,1,2,0),'missing':(0,1,2,0),'conflict':(0,1,2,0)}[kind]
    count=max(topology)+1
    # Distinct typed domains for common patterns; repeated roles intentionally
    # share one actual node type, but candidate domains remain explicit.
    types=['N' if kind in ('repeated','self') else f'T{j}' for j in range(count)]
    names=[tuple(f's{j}-{k}' for k in range(n)) for j in range(count)]
    entities={x:types[j] for j,dom in enumerate(names) for x in dom};roles=[];atoms=[];facts=[]
    for j,(l,r) in enumerate(zip(topology,topology[1:])):
        role='r0' if kind=='repeated' else f'r{j}'
        functional=kind in ('functional','conflict') or (kind=='path' and j%2==0)
        if role not in {x.name for x in roles}:roles.append(c.Role(role,types[l],types[r],functional))
        source='g0' if kind in ('filtered','conflict') and j%2==0 else None
        atoms.append(PatternAtom(f'x{l}',role,f'x{r}',source))
        for k,x in enumerate(names[l]):
            if kind=='missing' and k%3==0:continue
            if kind in ('skew_triangle','skew_square'):
                degree=n if j<len(topology)-2 and k%4==0 else 1 if j==len(topology)-2 else max(1,n//3)
            elif functional:degree=1
            else:degree=max(1,n//3)
            choices={names[r][(k+j)%n]}
            while len(choices)<degree:choices.add(rng.choice(names[r]))
            if kind=='self' and l==r and k%3!=0:choices.discard(x)
            for y in sorted(choices):
                facts.append(c.Fact(f'f{j}_{k}_{y}','scope',x,role,y,'g0' if rng.random()<.7 else 'g1'))
                if rng.random()<.2:facts.append(c.Fact(f'd{j}_{k}_{y}','scope',x,role,y,'g1'))
            if kind=='conflict' and k%4==0:
                y=names[r][(k+j+1)%n];facts.append(c.Fact(f'clash{j}_{k}','scope',x,role,y,'g1'))
    # Actual unrelated scope; never eligible. Scope guaranteed observed.
    role=roles[0];facts.append(c.Fact('foreign','foreign',names[topology[0]][0],role.name,names[topology[1]][-1],'foreign-g'))
    rng.shuffle(facts)
    w=c.Map(entities,tuple(roles),tuple(facts));variables=tuple(PatternVariable(f'x{j}',types[j],names[j]) for j in range(count))
    return w,PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],variables,tuple(atoms),strict)

def raw_oracle(w,q):
    variables={v.name:v for v in q.variables};statuses=[];tables=[]
    for j,a in enumerate(q.atoms):
        role=w.schema[a.role];rel={}
        for x in variables[a.left].subjects:
            raw=w.lookup(q.context,x,a.role);values={f.obj for f in raw};multi=not role.functional and len(values)>1
            all_ids=tuple(f.key for f in raw)
            matching=tuple(f for f in raw if a.source_group is None or f.source==a.source_group)
            allowed=tuple(f for f in matching if f.obj in variables[a.right].subjects and (a.left!=a.right or f.obj==x))
            if role.functional and len(values)>1:status='functional_conflict';allowed=()
            elif len(raw)==0:status='open_world_missing'
            elif q.strict_singleton and multi:status='ambiguous_nonfunctional_slot';allowed=()
            elif not matching:status='requested_source_absent'
            elif not allowed:status='observed_outside_declared_pair_domain'
            else:status='observed_multi_branch' if multi else 'observed'
            for f in allowed:rel.setdefault((x,f.obj),[]).append(f.key)
            statuses.append(PatternSlot(j,x,status,all_ids,tuple(f.key for f in allowed),multi))
        tables.append(rel)
    patterns=[];pos={v.name:j for j,v in enumerate(q.variables)};by={(s.atom,s.subject):s for s in statuses}
    for t in itertools.product(*(v.subjects for v in q.variables)):
        witness=[];multi=False
        for j,a in enumerate(q.atoms):
            x,y=t[pos[a.left]],t[pos[a.right]]
            if (x,y) not in tables[j]:break
            witness.append(tuple(tables[j][x,y]));multi=multi or by[j,x].observed_multivalued
        else:patterns.append(ObservedPattern(t,tuple(witness),multi))
    return tuple(sorted(patterns,key=lambda p:p.subjects)),tuple(statuses)

class TestObservedConjunctive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def read(self,w,i,method='hash',cap=1000000,limits=PatternBudget()):
        return read_observed_patterns(self.b,w,i,budget=cap,method=method,limits=limits)
    def test_exact_finite_oracle(self):
        for j,kind in enumerate(('path','triangle','square','skew_triangle','skew_square','repeated','self','functional','filtered','missing','conflict')):
            for strict in (False,True):
                w,i=fixture(self.c,86172+j,8,kind,strict);patterns,slots=raw_oracle(w,i)
                for method in ('hash','leapfrog'):
                    r=self.read(w,i,method)
                    self.assertTrue(r.complete_observed_enumeration,r.reason)
                    self.assertEqual((r.patterns,r.slots),(patterns,slots),(kind,strict,method))
                    self.assertFalse(r.global_fact_completeness or r.logical_proof or r.identity_verified or r.execution_permitted or r.write_permitted)
                    self.assertEqual(r.set_valued_slot_count,sum(x.observed_multivalued for x in slots))
    def test_budget_and_stale(self):
        w,i=fixture(self.c,81231,8,'skew_square')
        r=self.read(w,i)
        for cap in (0,1,32,128,1000,r.work_units-1,r.work_units):
            x=self.read(w,i,cap=cap);self.assertLessEqual(x.work_units,cap)
            if x.complete_observed_enumeration:self.assertEqual(x.patterns,r.patterns)
            else:self.assertFalse(x.patterns or x.slots or x.current_edges)
        for limits in (PatternBudget(max_rows=0),PatternBudget(max_slots=1),PatternBudget(max_rows_per_slot=0),PatternBudget(max_patterns=0),PatternBudget(max_nodes=1)):
            x=self.read(w,i,limits=limits);self.assertFalse(x.complete_observed_enumeration)
        x=w.revise(add=(self.c.Fact('new','foreign','s0-0','r0','s1-0','g1'),))
        self.assertEqual(x.scope_versions[i.context],i.scope_version)
        self.assertEqual(self.read(x,i).status,'refused')
        self.assertEqual(self.read(w,replace(i,scope_version='wrong')).status,'refused')
    def test_tampered_projection_search_and_foreign_view(self):
        w,i=fixture(self.c,87531,8,'triangle')
        orig=mod._project
        def omit(*args):
            rel,slots,edges=orig(*args);r=dict(rel[0]);r.pop(next(iter(r)))
            return (r,)+rel[1:],slots,edges
        with patch.object(mod,'_project',omit):self.assertEqual(self.read(w,i).status,'refused')
        def wrong_refs(*args):
            rel,slots,edges=orig(*args);return rel,slots,edges[:-1]
        with patch.object(mod,'_project',wrong_refs):self.assertEqual(self.read(w,i).status,'refused')
        orig=mod._search
        def drop(*a,**kw):
            r=orig(*a,**kw);return r[:-1]
        with patch.object(mod,'_search',drop):
            r=self.read(w,i);self.assertEqual(r.status,'refused');self.assertFalse(r.patterns)
        orig=mod.extract_view
        def foreign(w,q,b,**kw):return orig(w,replace(q,context='foreign',expected_scope_version=w.scope_versions['foreign']),b,**kw)
        with patch.object(mod,'extract_view',foreign):self.assertEqual(self.read(w,i).status,'refused')
    def test_source_filter_cannot_hide_actual_conflict(self):
        w,i=fixture(self.c,83331,8,'conflict')
        r=self.read(w,i);self.assertTrue(r.complete_observed_enumeration)
        self.assertTrue(any(x.status=='functional_conflict' for x in r.slots))
        for s in r.slots:
            if s.status=='functional_conflict':self.assertFalse(s.eligible_edge_ids)
        for p in r.patterns:
            self.assertFalse(any(s.status=='functional_conflict' and p.subjects[next(k for k,v in enumerate(i.variables) if v.name==i.atoms[s.atom].left)]==s.subject for s in r.slots))

if __name__=='__main__':unittest.main()
