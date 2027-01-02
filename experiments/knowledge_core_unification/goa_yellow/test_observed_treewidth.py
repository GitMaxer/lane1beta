import os,itertools,random,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent,PatternBudget
from .test_observed_conjunctive import raw_oracle
from . import observed_treewidth as mod
from .observed_treewidth import TreewidthIntent,TreewidthBudget,read_treewidth_count

TOPO={
 'path5':(((0,1),(1,2),(2,3),(3,4)),(0,1,2,3,4)),
 'star6':(((0,1),(0,2),(0,3),(0,4),(0,5)),(1,2,3,4,5,0)),
 'articulation':(((0,1),(1,2),(2,0),(2,3),(3,4),(4,2)),(0,1,3,4,2)),
 'edge_chain':(((0,1),(1,2),(2,0),(1,3),(3,2),(2,4),(4,3),(4,5)),(0,1,2,3,4,5)),
 'bridge':(((0,1),(1,2),(2,0),(2,3),(3,4),(4,5),(5,3)),(0,1,4,5,2,3)),
 'cycle_tail':(((0,1),(1,2),(2,3),(3,0),(3,4),(4,5)),(0,1,2,3,4,5)),
 'repeated_self':(((0,1),(0,1),(1,2),(2,0),(2,3),(3,3),(3,4)),(0,1,2,3,4)),
 'triangle':(((0,1),(1,2),(2,0)),(0,1,2)),
 'square':(((0,1),(1,2),(2,3),(3,0)),(0,1,2,3)),
 'path3':(((0,1),(1,2)),(0,2,1)),
 'path4':(((0,1),(1,2),(2,3)),(0,3,1,2)),
 'k4':(((0,1),(0,2),(0,3),(1,2),(1,3),(2,3)),(0,1,2,3)),
}
def fixture(c,seed,n,kind,regime='dense'):
    rng=random.Random(seed);topo,order=TOPO[kind];count=len(order)
    names=tuple(tuple(f's{j}-{k}' for k in range(n)) for j in range(count));types=tuple(f'T{j}' for j in range(count))
    entities={x:types[j] for j,dom in enumerate(names) for x in dom};roles=[];atoms=[];facts=[]
    for j,(l,r) in enumerate(topo):
        role=f'r{j}';functional=regime in ('functional','conflict') or regime=='filtered' and j%3==0
        roles.append(c.Role(role,types[l],types[r],functional))
        source='g0' if regime in ('filtered','conflict') and j%2==0 else None
        atoms.append(PatternAtom(f'x{l}',role,f'x{r}',source))
        for k,x in enumerate(names[l]):
            if regime in ('missing','filtered') and k%5==0:continue
            if regime=='complete':degree=n
            elif functional:degree=1
            elif regime=='sparse':degree=min(2,n)
            elif regime=='skew':degree=n if k%4==0 else max(1,n//3)
            else:degree=max(1,n//2)
            targets=sorted(rng.sample(names[r],min(n,degree)))
            for y in targets:
                facts.append(c.Fact(f'f{j}_{k}_{y}','scope',x,role,y,'g0' if rng.random()<.8 else 'g1'))
                if rng.random()<.1:facts.append(c.Fact(f'd{j}_{k}_{y}','scope',x,role,y,'duplicate-source'))
            if regime in ('conflict','filtered') and functional and k%4==0:
                y=next(t for t in names[r] if t not in targets);facts.append(c.Fact(f'clash{j}_{k}','scope',x,role,y,'g1'))
    rng.shuffle(facts);w=c.Map(entities,tuple(roles),tuple(facts));vs=tuple(PatternVariable(f'x{j}',types[j],names[j]) for j in range(count))
    p=PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],vs,tuple(atoms))
    return w,p,tuple(f'x{j}' for j in order)

class TestObservedTreewidth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def read(self,w,i,method='bucket',cap=1000000,limits=TreewidthBudget()):
        return read_treewidth_count(self.b,w,i,budget=cap,method=method,limits=limits)
    def test_exact_oracle_count_tables_selected_all(self):
        for j,k in enumerate(('path5','star6','articulation','edge_chain','bridge','cycle_tail','repeated_self','triangle','square','path3','path4')):
            for regime in ('dense','functional','filtered','conflict'):
                w,p,order=fixture(self.c,282731+j,4,k,regime)
                truth,slots=raw_oracle(w,p)
                chosen=tuple(dict.fromkeys([x.subjects for x in truth[:2]]+[tuple(v.subjects[-1] for v in p.variables)]))
                for method in ('bucket','stream_hash'):
                    for obj in ('count','selected','all'):
                        i=TreewidthIntent(p,order,method=='bucket',chosen if obj=='selected' else (),obj=='all')
                        r=self.read(w,i,method)
                        self.assertTrue(r.count_independently_verified,(k,regime,method,obj,r.reason))
                        self.assertTrue(r.decomposition_independently_verified);self.assertLessEqual(r.width,2)
                        self.assertEqual((r.pattern_count,r.slots),(len(truth),slots))
                        self.assertFalse(r.global_fact_completeness or r.logical_proof or r.identity_verified or r.execution_permitted or r.write_permitted)
                        if i.include_tables:
                            self.assertTrue(r.tables_independently_verified);self.assertEqual(len(r.tables),len(p.variables))
                            self.assertEqual(dict(r.tables[-1].entries).get((),0),len(truth))
                        if obj=='all':self.assertEqual(r.expanded_patterns,truth)
                        if obj=='selected':
                            by={x.subjects:x for x in truth}
                            self.assertEqual(tuple(s.observed for s in r.selected),tuple(by.get(t) for t in chosen))
    def test_large_complete_exact_count_and_output_refusal(self):
        w,p,order=fixture(self.c,480121,16,'articulation','complete')
        i=TreewidthIntent(p,order,True,expand_all=True)
        a=self.read(w,i,cap=10000000)
        self.assertTrue(a.count_independently_verified);self.assertEqual(a.pattern_count,16**5)
        self.assertFalse(a.expansion_independently_verified or a.expanded_patterns)
        b=self.read(w,i,cap=10000000,limits=TreewidthBudget(max_output_cells=1))
        self.assertTrue(b.count_independently_verified);self.assertFalse(b.tables_independently_verified or b.tables)
        for limits in (TreewidthBudget(max_count=10),TreewidthBudget(max_table_cells=1),TreewidthBudget(max_total_cells=2)):
            r=self.read(w,i,cap=10000000,limits=limits);self.assertFalse(r.count_independently_verified);self.assertIsNone(r.pattern_count)
        for cap in (0,1,1000,10000,a.work_units-1,a.work_units):
            r=self.read(w,i,cap=cap);self.assertLessEqual(r.work_units,cap)
            if r.count_independently_verified:self.assertEqual(r.pattern_count,a.pattern_count)
            else:self.assertFalse(r.tables or r.current_edges or r.selected or r.expanded_patterns)
    def test_small_final_count_not_confused_with_large_intermediate(self):
        w,p,order=fixture(self.c,973221,8,'path5','complete')
        # Actual new external snapshot with last relation absent; prior leaf
        # messages can exceed final count cap, but exact final count is zero.
        removed=tuple(f.key for f in w.facts if f.role=='r3')
        x=w.revise(retract=removed);p=replace(p,generation=x.version,scope_version=x.scope_versions[p.context])
        i=TreewidthIntent(p,order,True)
        r=self.read(x,i,cap=1000000,limits=TreewidthBudget(max_count=1))
        self.assertTrue(r.count_independently_verified)
        self.assertEqual(r.pattern_count,0)
        self.assertTrue(any(value>1 for table in r.tables for _,value in table.entries))
    def test_independent_decomposition_rip_and_table_tamper(self):
        w,p,order=fixture(self.c,883731,4,'articulation','complete');i=TreewidthIntent(p,order,True)
        original=mod._derive
        for tamper in ('separator','parent','omit'):
            def bad(*a,**kw):
                bags=original(*a,**kw)
                if tamper=='separator':return (replace(bags[0],separator=()),)+bags[1:]
                if tamper=='parent':return (replace(bags[0],parent=None),)+bags[1:]
                return bags[:-1]
            with patch.object(mod,'_derive',bad):
                r=self.read(w,i);self.assertEqual(r.status,'refused');self.assertFalse(r.decomposition_independently_verified or r.count_independently_verified)
        producer=mod._bucket_count
        def wrong(*a,**kw):
            n,t,c=producer(*a,**kw);x=dict(t[0]);key=next(iter(x));x[key]+=1;return n,(x,)+t[1:],c
        with patch.object(mod,'_bucket_count',wrong):
            self.assertEqual(self.read(w,i).status,'refused')
        w,p,order=fixture(self.c,991731,4,'k4','complete')
        self.assertEqual(self.read(w,TreewidthIntent(p,order)).status,'refused')
        w,p,order=fixture(self.c,10231,4,'star6','complete')
        wrong_order=('x0',)+tuple(x for x in order if x!='x0')
        self.assertEqual(self.read(w,TreewidthIntent(p,wrong_order)).status,'refused')
    def test_current_source_scope_and_strict_ambiguity(self):
        w,p,order=fixture(self.c,173831,6,'edge_chain','filtered');i=TreewidthIntent(p,order)
        r=self.read(w,i);self.assertTrue(r.count_independently_verified)
        p0=replace(p,strict_singleton=True);r0=self.read(w,TreewidthIntent(p0,order))
        self.assertTrue(r0.count_independently_verified);self.assertLessEqual(r0.pattern_count,r.pattern_count)
        f=next(f for f in w.facts if f.scope==p.context and f.source=='g0')
        x=w.revise(retract=(f.key,),add=(replace(f,source='new-group'),))
        self.assertEqual(self.read(x,i).status,'refused')
        new=replace(p,generation=x.version)
        self.assertEqual(self.read(x,replace(i,pattern=new)).status,'refused')
        new=replace(new,scope_version=x.scope_versions[p.context]);a=self.read(x,replace(i,pattern=new))
        self.assertTrue(a.count_independently_verified);self.assertEqual(a.pattern_count,len(raw_oracle(x,new)[0]))
if __name__=='__main__':unittest.main()
