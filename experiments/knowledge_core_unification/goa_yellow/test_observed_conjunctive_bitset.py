"""Fresh finite-domain exact bitset/strong hash parity and cap tests."""
import os,random,unittest
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent,PatternBudget,read_observed_patterns
from .test_observed_conjunctive import fixture,raw_oracle
from . import observed_conjunctive_bitset as mod

def dense_fixture(c,seed,n,kind):
    rng=random.Random(seed);count=4 if kind in ('square','skew_square') else 3
    types=tuple(f'T{j}' for j in range(count));names=tuple(tuple(f's{j}-{k}' for k in range(n)) for j in range(count))
    entities={x:types[j] for j,dom in enumerate(names) for x in dom};roles=[];atoms=[];facts=[]
    for j in range(count):
        r=(j+1)%count;role=f'r{j}';functional=j==count-1 or kind=='functional'
        roles.append(c.Role(role,types[j],types[r],functional))
        source='g0' if kind=='filtered' and j%2==0 else None;atoms.append(PatternAtom(f'x{j}',role,f'x{r}',source))
        for k,x in enumerate(names[j]):
            if kind=='filtered' and k%7==0:continue
            if functional:degree=1
            elif kind in ('skew_triangle','skew_square'):degree=n if k%8==0 else max(1,n//4)
            elif kind=='sparse':degree=2
            elif kind=='square':degree=max(1,n//3)
            else:degree=max(1,n//2)
            target=set(rng.sample(names[r],min(n,degree)))
            for y in sorted(target):
                facts.append(c.Fact(f'f{j}_{k}_{y}','scope',x,role,y,'g0' if rng.random()<.8 else 'g1'))
            if kind=='filtered' and functional and k%11==0:
                y=next(t for t in names[r] if t not in target);facts.append(c.Fact(f'clash{j}_{k}','scope',x,role,y,'g1'))
    rng.shuffle(facts);w=c.Map(entities,tuple(roles),tuple(facts));vs=tuple(PatternVariable(f'x{j}',types[j],names[j]) for j in range(count))
    return w,PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],vs,tuple(atoms))

LIMITS=PatternBudget(max_rows=32768,max_patterns=8192)

class TestBitset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_oracle_at_word_boundaries(self):
        for j,n in enumerate((12,29,30,31,59,60,61,64,96,128)):
            w,i=dense_fixture(self.c,65231+j,n,'sparse');truth,slots=raw_oracle(w,i)
            for m in ('hash','hash_mrv','bitset','bitset_mrv'):
                r=read_observed_patterns(self.b,w,i,budget=10000000,method=m,limits=LIMITS)
                self.assertTrue(r.complete_observed_enumeration,r.reason);self.assertEqual((r.patterns,r.slots),(truth,slots))
    def test_dense_square_strict_and_conflict(self):
        for j,k in enumerate(('dense','skew_triangle','square','skew_square','filtered','functional')):
            w,i=dense_fixture(self.c,99510+j,12,k)
            for strict in (False,True):
                i=replace(i,strict_singleton=strict);truth,slots=raw_oracle(w,i)
                for m in ('hash_mrv','bitset','bitset_mrv'):
                    r=read_observed_patterns(self.b,w,i,budget=1000000,method=m,limits=LIMITS)
                    self.assertTrue(r.complete_observed_enumeration);self.assertEqual((r.patterns,r.slots),(truth,slots))
    def test_tamper_and_caps(self):
        from unittest.mock import patch
        w,i=dense_fixture(self.c,88771,16,'dense')
        full=read_observed_patterns(self.b,w,i,budget=10000000,method='bitset',limits=LIMITS)
        self.assertTrue(full.complete_observed_enumeration)
        for cap in (0,1,1000,10000,full.work_units-1,full.work_units):
            r=read_observed_patterns(self.b,w,i,budget=cap,method='bitset',limits=LIMITS)
            self.assertLessEqual(r.work_units,cap)
            if r.complete_observed_enumeration:self.assertEqual(r.patterns,full.patterns)
            else:self.assertFalse(r.patterns or r.current_edges or r.slots)
        original=mod.search_bitset
        def drop(*a,**kw):return original(*a,**kw)[:-1]
        with patch.object(mod,'search_bitset',drop):
            r=read_observed_patterns(self.b,w,i,budget=10000000,method='bitset',limits=LIMITS)
            self.assertEqual(r.status,'refused')
    def test_over_limit_domain_refused(self):
        with self.assertRaises(ValueError):PatternVariable('x','T',tuple(str(j) for j in range(129)))

if __name__=='__main__':unittest.main()
