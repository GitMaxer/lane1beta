import os,itertools,random,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent,PatternBudget
from . import observed_distinct_sources as m

def fixture(c,seed,n,regime):
    rng=random.Random(seed);names=tuple(f'x{j}' for j in range(min(n+1,6)));topology=tuple(j%len(names) for j in range(n+1));entities={x:'N' for x in names};entities['other']='N'
    roles=tuple(c.Role(f'r{j}','N','N',regime in ('conflict','functional')) for j in range(n));facts=[]
    for j in range(n):
        if regime=='missing' and j==n-1:continue
        if regime=='rich':groups=tuple(f'g{k}' for k in range(n+4))
        elif regime=='hall':groups=tuple(f'g{k}' for k in range(max(1,n-1)))
        elif regime=='subset_hall':groups=('g0','g1') if j<3 else tuple(f'g{k}' for k in range(n+4))
        elif regime=='augment':groups=tuple(f'g{k}' for k in (j,(j+1)%n))
        elif regime=='filtered':groups=('g0',f'g{j+1}')
        elif regime=='random':groups=tuple(f'g{k}' for k in rng.sample(range(n+2),rng.randint(1,min(n+2,4))))
        else:groups=(f'g{j}',)
        for k,g in enumerate(groups):
            facts.append(c.Fact(f'f{j}-{k}','scope',names[topology[j]],roles[j].name,names[topology[j+1]],g))
            if k%3==0:facts.append(c.Fact(f'd{j}-{k}','scope',names[topology[j]],roles[j].name,names[topology[j+1]],g))
        if regime in ('conflict','strict') and j==n-1:facts.append(c.Fact('clash','scope',names[topology[j]],roles[j].name,'other','outside'))
    facts.append(c.Fact('foreign','foreign',names[0],roles[0].name,names[1],'foreign-g'))
    rng.shuffle(facts);w=c.Map(entities,roles,tuple(facts))
    vs=tuple(PatternVariable(f'v{j}','N',(name,'other')) for j,name in enumerate(names))
    atoms=tuple(PatternAtom(f'v{topology[j]}',roles[j].name,f'v{topology[j+1]}','g0' if regime=='filtered' and j<2 else None) for j in range(n))
    q=PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],vs,atoms,regime=='strict')
    return w,m.DistinctSourceIntent(q,names)

def oracle(w,request):
    i=request.pattern;p={v.name:x for v,x in zip(i.variables,request.subjects)};support=[]
    for a in i.atoms:
        raw=w.lookup(i.context,p[a.left],a.role);values={f.obj for f in raw};roles=w.schema[a.role]
        if (roles.functional or i.strict_singleton) and len(values)>1:raw=()
        groups={}
        for f in raw:
            if f.obj==p[a.right] and (a.source_group is None or f.source==a.source_group):groups.setdefault(f.source,set()).add(f.key)
        support.append(groups)
    if not all(support):return 'unqualified_observed_pattern',support
    # Independent exhaustive Hall oracle, no matching implementation.
    for size in range(1,len(support)+1):
        for aa in itertools.combinations(range(len(support)),size):
            if len(set().union(*(set(support[a]) for a in aa)))<size:return 'insufficient_distinct_labels',support
    return 'distinct_labels',support

def check(w,q,r,cap):
    expected,support=oracle(w,q)
    assert r.work_units<=cap and not(r.logical_proof or r.empirical_independence or r.identity_verified or r.global_fact_completeness or r.execution_permitted or r.write_permitted)
    if not r.qualified:
        assert not(r.choices or r.deficit or r.slots or r.current_edges);return
    assert r.status==expected,(r.status,expected)
    if expected=='distinct_labels':
        assert len(r.choices)==len(support) and len({c.source_group for c in r.choices})==len(support)
        assert tuple(c.atom for c in r.choices)==tuple(range(len(support)))
        assert all(c.edge_id in support[c.atom][c.source_group] for c in r.choices)
    elif expected=='insufficient_distinct_labels':
        assert not r.choices and r.deficit
        a=r.deficit.atoms;groups=set().union(*(set(support[x]) for x in a))
        assert groups==set(r.deficit.source_groups) and len(groups)<len(a)==len(set(a))
    else:assert not(r.deficit or r.choices)

class TestDistinctSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_oracle_cap(self):
        for n in (2,3,5,8):
            for j,regime in enumerate(('rich','hall','subset_hall','augment','filtered','random','missing','conflict','strict')):
                w,q=fixture(self.c,8137+j,n,regime)
                for method in ('augment','augment_free_first','stream','hall_then_augment'):
                    r=m.qualify_distinct_sources(self.b,w,q,budget=1000000,method=method)
                    self.assertTrue(r.qualified,r.reason);check(w,q,r,1000000)
                    for cap in (0,1,r.work_units-1,r.work_units):check(w,q,m.qualify_distinct_sources(self.b,w,q,budget=cap,method=method),cap)
    def test_current_and_tamper(self):
        w,q=fixture(self.c,217,5,'rich');read=lambda w,q:m.qualify_distinct_sources(self.b,w,q,budget=1000000)
        r=read(w,q);self.assertEqual(r.status,'distinct_labels')
        bad=w.revise(add=(self.c.Fact('new','foreign','x0','r0','x1','foreign'),))
        self.assertEqual(read(bad,q).status,'refused')
        self.assertEqual(read(w,replace(q,pattern=replace(q.pattern,scope_version='wrong'))).status,'refused')
        with patch.object(m,'_augment',return_value=(r.choices[:-1],None)):self.assertEqual(read(w,q).status,'refused')
        with patch.object(m,'_augment',return_value=((),m.HallDeficit((0,1),('g0',)))):self.assertEqual(read(w,q).status,'refused')
        with patch.object(m,'_augment',return_value=((replace(r.choices[0],edge_id='foreign'),)+r.choices[1:],None)):self.assertEqual(read(w,q).status,'refused')
        w,q=fixture(self.c,217,5,'subset_hall');r=read(w,q);self.assertEqual(r.status,'insufficient_distinct_labels')
        with patch.object(m,'_augment',return_value=((),replace(r.deficit,source_groups=()))):self.assertEqual(read(w,q).status,'refused')
    def test_scope_and_repeat_slots(self):
        w,q=fixture(self.c,282,3,'rich')
        q=replace(q,pattern=replace(q.pattern,atoms=q.pattern.atoms+(replace(q.pattern.atoms[0],source_group='g1'),)))
        r=m.qualify_distinct_sources(self.b,w,q,budget=1000000);check(w,q,r,1000000);self.assertTrue(r.qualified)
        self.assertEqual(r.choices[-1].source_group,'g1')
        r=m.qualify_distinct_sources(self.b,w,q,budget=1000000,limits=PatternBudget(max_rows_per_slot=1));self.assertFalse(r.qualified)
if __name__=='__main__':unittest.main()
