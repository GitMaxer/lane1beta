import os,itertools,random,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent,PatternBudget,read_observed_patterns
from .test_observed_conjunctive import fixture,raw_oracle
from . import observed_factorized as mod
from .observed_factorized import FactorizedIntent,FactorizedBudget,FactorBlock,read_factorized_patterns

def fanout_fixture(c,seed,n,kind):
    rng=random.Random(seed)
    count=3 if kind.startswith('triangle') or kind=='path3' else 4
    cycle=kind not in ('path3','path4')
    names=tuple(tuple(f's{j}-{k}' for k in range(n)) for j in range(count));types=tuple(f'T{j}' for j in range(count))
    entities={x:types[j] for j,dom in enumerate(names) for x in dom};roles=[];atoms=[];facts=[]
    for j in range(count if cycle else count-1):
        r=(j+1)%count;role=f'r{j}'
        functional=kind in ('triangle_sparse','square_sparse') or kind=='triangle_filtered' and j==2
        roles.append(c.Role(role,types[j],types[r],functional))
        source='g0' if kind=='triangle_filtered' and j%2==0 else None;atoms.append(PatternAtom(f'x{j}',role,f'x{r}',source))
        for k,x in enumerate(names[j]):
            if kind=='triangle_filtered' and k%7==0:continue
            if functional:degree=1
            elif kind in ('square_skew','triangle_skew'):degree=n if k%4==0 else max(1,n//3)
            elif kind=='square_separator_sparse' and j in (0,1):degree=1
            elif kind=='triangle_close_sparse' and j==0:degree=1
            else:degree=max(1,3*n//4)
            targets=sorted(rng.sample(names[r],min(n,degree)))
            for y in targets:
                facts.append(c.Fact(f'f{j}_{k}_{y}','scope',x,role,y,'g0' if rng.random()<.75 else 'g1'))
            if kind=='triangle_filtered' and functional and k%4==0:
                y=next(t for t in names[r] if t not in targets);facts.append(c.Fact(f'clash{j}_{k}','scope',x,role,y,'g1'))
    rng.shuffle(facts);w=c.Map(entities,tuple(roles),tuple(facts));vs=tuple(PatternVariable(f'x{j}',types[j],names[j]) for j in range(count))
    return w,PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],vs,tuple(atoms))

def factor_truth(i,sep,patterns):
    names=tuple(v.name for v in i.variables);free=tuple(x for x in names if x not in sep);pos={x:j for j,x in enumerate(names)};blocks={}
    for p in patterns:
        key=tuple(p.subjects[pos[x]] for x in sep);choices=blocks.setdefault(key,[set() for _ in free])
        for j,x in enumerate(free):choices[j].add(p.subjects[pos[x]])
    return tuple(FactorBlock(k,tuple(tuple(sorted(x)) for x in vs)) for k,vs in sorted(blocks.items()))

class TestObservedFactorized(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def read(self,w,i,method='separator',cap=1000000,limits=FactorizedBudget()):
        return read_factorized_patterns(self.b,w,i,budget=cap,method=method,limits=limits)
    def test_exact_oracle_count_blocks_selected_and_all(self):
        for j,k in enumerate(('triangle','triangle_sparse','triangle_filtered','square','square_skew','square_separator_sparse','path3','path4')):
            w,p=fanout_fixture(self.c,85231+j,6,k)
            for strict in (False,True):
                p=replace(p,strict_singleton=strict);truth,slots=raw_oracle(w,p)
                sep=('x1',) if k=='path3' else ('x1','x2') if k=='path4' else ('x0','x1') if len(p.variables)==3 else ('x0','x2')
                blocks=factor_truth(p,sep,truth)
                chosen=tuple(dict.fromkeys([x.subjects for x in truth[:3]]+[tuple(v.subjects[-1] for v in p.variables)]))
                for method in ('separator','separator_adaptive','enumerate','enumerate_independent'):
                    for mode in (('count','selected') if method=='enumerate_independent' else ('count','blocks','all','selected')):
                        i=FactorizedIntent(p,sep,mode in ('blocks','all'),chosen if mode=='selected' else (),mode=='all')
                        r=self.read(w,i,method)
                        self.assertTrue(r.count_independently_verified,(k,method,mode,r.reason))
                        self.assertEqual((r.pattern_count,r.slots),(len(truth),slots))
                        self.assertFalse(r.logical_proof or r.global_fact_completeness or r.identity_verified or r.execution_permitted or r.write_permitted)
                        if i.include_blocks:self.assertTrue(r.blocks_independently_verified);self.assertEqual(r.blocks,blocks)
                        else:self.assertFalse(r.blocks)
                        if i.expand_all:self.assertTrue(r.expansion_independently_verified);self.assertEqual(r.expanded_patterns,truth)
                        if i.selected_assignments:
                            self.assertTrue(r.selection_independently_verified);by={x.subjects:x for x in truth}
                            for s,t in zip(r.selected,chosen):
                                self.assertEqual(s.subjects,t);self.assertEqual(s.observed,by.get(t))
                                if t not in by:self.assertTrue(s.unresolved_atoms)
    def test_oversized_count_blocks_and_expansion_atomic(self):
        w,p=fanout_fixture(self.c,5531,12,'square')
        i=FactorizedIntent(p,('x0','x2'),True,expand_all=True)
        a=self.read(w,i,cap=10000000);self.assertTrue(a.count_independently_verified)
        self.assertGreater(a.pattern_count,100)
        limits=FactorizedBudget(pattern=PatternBudget(max_rows=32768,max_patterns=1))
        r=self.read(w,i,limits=limits);self.assertEqual(r.pattern_count,a.pattern_count);self.assertTrue(r.blocks_independently_verified);self.assertFalse(r.expansion_independently_verified or r.expanded_patterns)
        for limits in (FactorizedBudget(max_blocks=0),FactorizedBudget(max_choice_entries=1)):
            r=self.read(w,i,limits=limits)
            self.assertTrue(r.count_independently_verified);self.assertFalse(r.blocks_independently_verified or r.blocks or r.expanded_patterns)
        r=self.read(w,i,limits=FactorizedBudget(max_count=a.pattern_count-1))
        self.assertFalse(r.count_independently_verified);self.assertIsNone(r.pattern_count)
        for cap in (0,1,1000,10000,a.work_units-1,a.work_units):
            r=self.read(w,i,cap=cap)
            self.assertLessEqual(r.work_units,cap)
            if r.count_independently_verified:self.assertEqual(r.pattern_count,a.pattern_count)
            else:self.assertFalse(r.blocks or r.current_edges or r.selected or r.expanded_patterns)
            if r.expansion_independently_verified:self.assertEqual(r.expanded_patterns,a.expanded_patterns)
    def test_adversarial_block_count_and_current_pin(self):
        w,p=fanout_fixture(self.c,85331,6,'triangle');i=FactorizedIntent(p,('x0','x1'),True)
        orig=mod._factor_producer
        for tamper in ('omit','duplicate','count','choice'):
            def bad(*a,**kw):
                n,b,keep=orig(*a,**kw)
                if tamper=='omit':b=b[:-1]
                elif tamper=='duplicate':b=b+(b[0],)
                elif tamper=='count':n+=1
                else:
                    block=b[0];b=(replace(block,free_choices=(block.free_choices[0][:-1],)+block.free_choices[1:]),)+b[1:]
                return n,b,keep
            with patch.object(mod,'_factor_producer',bad):
                r=self.read(w,i);self.assertEqual(r.status,'refused');self.assertFalse(r.count_independently_verified or r.blocks)
        i_all=replace(i,expand_all=True)
        enum=mod._enumerate_stream
        for tamper in ('omit','duplicate'):
            def bad_enum(*a,**kw):
                n,b,keep,t=enum(*a,**kw)
                return n,b,keep,t[:-1] if tamper=='omit' else t[:-1]+(t[0],)
            with patch.object(mod,'_enumerate_stream',bad_enum):
                r=self.read(w,i_all,'enumerate');self.assertEqual(r.status,'refused');self.assertFalse(r.expansion_independently_verified)
        i_select=replace(i,include_blocks=False,selected_assignments=(tuple(v.subjects[0] for v in p.variables),))
        sel=mod._selected
        def wrong_selected(*a,**kw):
            r=sel(*a,**kw);return replace(r,status='fabricated')
        with patch.object(mod,'_selected',wrong_selected):
            r=self.read(w,i_select);self.assertEqual(r.status,'refused');self.assertFalse(r.selection_independently_verified)
        x=w.revise(add=(self.c.Fact('later','foreign','s0-0','r0','s1-0','source-new'),))
        self.assertEqual(x.scope_versions[p.context],p.scope_version);self.assertEqual(self.read(x,i).status,'refused')
        self.assertEqual(self.read(w,replace(i,pattern=replace(p,scope_version='wrong'))).status,'refused')
    def test_invalid_separator_and_selected_domain(self):
        w,p=fanout_fixture(self.c,7533,6,'square')
        with self.assertRaises(ValueError):FactorizedIntent(p,('x0','x1'))
        t=tuple(v.subjects[0] for v in p.variables);i=FactorizedIntent(p,('x0','x2'),selected_assignments=(('foreign',)+t[1:],))
        self.assertEqual(self.read(w,i).status,'refused')
        # Triangle source-filter conflict cannot become observed compatible.
        w,p=fanout_fixture(self.c,7531,8,'triangle_filtered');i=FactorizedIntent(p,('x0','x1'),selected_assignments=(tuple(v.subjects[0] for v in p.variables),))
        r=self.read(w,i);self.assertTrue(r.count_independently_verified);self.assertTrue(r.selection_independently_verified)
        self.assertTrue(any(x.status=='functional_conflict' for x in r.slots))

if __name__=='__main__':unittest.main()
