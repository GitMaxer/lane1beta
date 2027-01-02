import os,itertools,random,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent,PatternBudget
from .observed_treewidth import TreewidthBudget
from .test_observed_conjunctive import raw_oracle
from .benchmark_observed_treewidth import raw_inventory
from . import observed_cutset as mod
from .observed_cutset import CutsetIntent,CutsetBudget,read_cutset_count

K4=((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))
TOPO={
 'k4':(K4,(0,),(1,2,3)),
 'k4_tail':(K4+((3,4),(4,5)),(0,),(1,2,5,4,3)),
 'k4_forest':(K4+((3,4),(4,5)),(3,),(0,1,2,4,5)),
 'overlap':(K4+((2,4),(3,4)),(0,),(1,2,3,4)),
 'wheel':(((0,1),(1,2),(2,3),(3,0),(4,0),(4,1),(4,2),(4,3)),(4,),(0,1,2,3)),
 'two_cutset':(K4+((3,4),(4,5)),(0,3),(1,2,4,5)),
 'k4_two':(K4,(0,1),(2,3)),
 'star6':(((0,1),(0,2),(0,3),(0,4),(0,5)),(0,),(1,2,3,4,5)),
 'articulation':(((0,1),(1,2),(2,0),(2,3),(3,4),(4,2)),(2,),(0,1,3,4)),
 'self_cross':(((0,0),(0,1),(1,2),(2,0),(2,3),(3,3),(3,4)),(0,),(1,2,3,4)),
}
def fixture(c,seed,n,kind,regime='dense'):
    rng=random.Random(seed);topo,cutset,order=TOPO[kind];count=len(cutset)+len(order)
    names=tuple(tuple(f's{j}-{k}' for k in range(n)) for j in range(count));types=tuple(f'T{j}' for j in range(count))
    entities={x:types[j] for j,dom in enumerate(names) for x in dom};roles=[];atoms=[];facts=[]
    for j,(l,r) in enumerate(topo):
        role=f'r{j}';functional=regime in ('functional','conflict') or regime=='filtered' and j%2==0
        roles.append(c.Role(role,types[l],types[r],functional));source='g0' if regime in ('filtered','conflict') and j%2==0 else None
        atoms.append(PatternAtom(f'x{l}',role,f'x{r}',source))
        for k,x in enumerate(names[l]):
            if regime in ('filtered','missing') and k%5==0:continue
            if regime=='complete':degree=n
            elif functional:degree=1
            elif regime=='sparse':degree=min(2,n)
            elif regime=='skew':degree=n if k%4==0 else max(1,n//3)
            else:degree=max(1,n//2)
            targets=sorted(rng.sample(names[r],min(n,degree)))
            for y in targets:
                facts.append(c.Fact(f'f{j}_{k}_{y}','scope',x,role,y,'g0' if rng.random()<.8 else 'g1'))
                if rng.random()<.1:facts.append(c.Fact(f'd{j}_{k}_{y}','scope',x,role,y,'duplicate-source'))
            if regime in ('conflict','filtered') and functional and k%4==0 and len(targets)<n:
                y=next(t for t in names[r] if t not in targets);facts.append(c.Fact(f'clash{j}_{k}','scope',x,role,y,'g1'))
    rng.shuffle(facts);w=c.Map(entities,tuple(roles),tuple(facts));vs=tuple(PatternVariable(f'x{j}',types[j],names[j]) for j in range(count))
    p=PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],vs,tuple(atoms))
    return w,p,tuple(f'x{j}' for j in cutset),tuple(f'x{j}' for j in order)

def raw_condition_oracle(w,p,cutset,order):
    truth,slots=raw_oracle(w,p);names,domains,tables,_=raw_inventory(w,p);pos={x:j for j,x in enumerate(names)}
    counts={}
    for observed in truth:
        key=tuple(observed.subjects[pos[x]] for x in cutset);counts[key]=counts.get(key,0)+1
    # Independent raw residual components, guard compatibility and component
    # assignment enumeration over actual pair tables.
    residual=set(order);adj={x:set() for x in order}
    for a in p.atoms:
        if a.left in residual and a.right in residual and a.left!=a.right:
            adj[a.left].add(a.right);adj[a.right].add(a.left)
    comps=[];left=set(order)
    while left:
        x=min(left);seen={x};front=[x]
        while front:
            x=front.pop()
            for y in adj[x]-seen:seen.add(y);front.append(y)
        left-=seen;comps.append(tuple(x for x in order if x in seen))
    comps.sort(key=lambda xs:order.index(xs[-1]));rows=[]
    for key in itertools.product(*(domains[x] for x in cutset)):
        fixed=dict(zip(cutset,key))
        guard=all((fixed[a.left],fixed[a.right]) in t for a,t in zip(p.atoms,tables) if a.left in fixed and a.right in fixed)
        roots=[]
        if guard:
            for comp in comps:
                n=0
                relevant=[(a,t) for a,t in zip(p.atoms,tables) if a.left in comp or a.right in comp]
                for vals in itertools.product(*(domains[x] for x in comp)):
                    v=dict(fixed);v.update(zip(comp,vals))
                    if all((v[a.left],v[a.right]) in t for a,t in relevant):n+=1
                roots.append((order.index(comp[-1]),n))
        total=1 if guard else 0
        for _,n in roots:total*=n
        assert total==counts.get(key,0)
        rows.append((key,guard,total,tuple(roots)))
    return truth,slots,tuple(rows)

class TestCutset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def read(self,w,i,method='condition_bucket',cap=1000000,limits=CutsetBudget()):
        return read_cutset_count(self.b,w,i,budget=cap,method=method,limits=limits)
    def test_exact_conditions_count_components_selected_all(self):
        for j,k in enumerate(TOPO):
            for regime in ('dense','functional','filtered','conflict'):
                w,p,cutset,order=fixture(self.c,671201+j,3,k,regime)
                truth,slots,conditions=raw_condition_oracle(w,p,cutset,order)
                chosen=tuple(dict.fromkeys([x.subjects for x in truth[:2]]+[tuple(v.subjects[-1] for v in p.variables)]))
                for method in ('condition_bucket','condition_stream','direct_stream'):
                    for obj in ('count','selected','all'):
                        i=CutsetIntent(p,cutset,order,method!='direct_stream',chosen if obj=='selected' else (),obj=='all')
                        r=self.read(w,i,method)
                        self.assertTrue(r.count_independently_verified,(k,regime,method,obj,r.reason))
                        self.assertEqual((r.pattern_count,r.slots),(len(truth),slots))
                        self.assertFalse(r.global_fact_completeness or r.logical_proof or r.identity_verified or r.execution_permitted or r.write_permitted)
                        if i.include_conditions:
                            self.assertTrue(r.condition_coverage_independently_verified and r.condition_output_independently_verified)
                            self.assertEqual(tuple((c.values,c.observed_guard_compatible,c.pattern_count,c.component_counts) for c in r.conditions),conditions)
                            self.assertEqual(r.conditions_checked,r.cutset_universe)
                        else:self.assertFalse(r.conditions)
                        if obj=='all':self.assertEqual(r.expanded_patterns,truth)
                        if obj=='selected':
                            by={p.subjects:p for p in truth};self.assertEqual(tuple(s.observed for s in r.selected),tuple(by.get(t) for t in chosen))
    def test_caps_and_large_count(self):
        w,p,cutset,order=fixture(self.c,81301,8,'k4_tail','complete');i=CutsetIntent(p,cutset,order,True,expand_all=True)
        a=self.read(w,i,cap=10000000);self.assertTrue(a.count_independently_verified,a.reason)
        self.assertEqual(a.pattern_count,8**6);self.assertFalse(a.expansion_independently_verified or a.expanded_patterns)
        for limits in (CutsetBudget(max_condition_assignments=1),CutsetBudget(max_total_message_cells=1),CutsetBudget(tree=TreewidthBudget(max_count=1))):
            r=self.read(w,i,cap=10000000,limits=limits);self.assertFalse(r.count_independently_verified or r.conditions)
        r=self.read(w,i,cap=10000000,limits=CutsetBudget(max_condition_output=1))
        self.assertTrue(r.count_independently_verified);self.assertFalse(r.condition_output_independently_verified or r.conditions)
        for cap in (0,1,1000,10000,a.work_units-1,a.work_units):
            r=self.read(w,i,cap=cap);self.assertLessEqual(r.work_units,cap)
            if r.count_independently_verified:self.assertEqual(r.pattern_count,a.pattern_count)
            else:self.assertFalse(r.conditions or r.current_edges or r.selected or r.expanded_patterns)
    def test_adversarial_key_factor_table_and_stale(self):
        w,p,cutset,order=fixture(self.c,19131,4,'k4_tail','complete');i=CutsetIntent(p,cutset,order,True)
        orig=mod._condition_keys
        for tamper in ('omit','duplicate','reverse'):
            def bad(*a):
                keys=tuple(orig(*a))
                if tamper=='omit':return keys[:-1]
                if tamper=='duplicate':return keys[:-1]+(keys[0],)
                return keys[::-1]
            with patch.object(mod,'_condition_keys',bad):self.assertEqual(self.read(w,i).status,'refused')
        orig_condition=mod._condition
        def wrong(prepared,*a):
            guard,fs=orig_condition(prepared,*a)
            if a[-1]=='join':
                j=next(j for j,(scope,_) in enumerate(fs) if len(scope)==1)
                fs=fs[:j]+((fs[j][0],{}),)+fs[j+1:]
            return guard,fs
        with patch.object(mod,'_condition',wrong):self.assertEqual(self.read(w,i).status,'refused')
        orig_bucket=mod._condition_bucket
        def wrong_table(*a):
            n,t,c,roots=orig_bucket(*a);x=dict(t[0]);x[next(iter(x))]+=1
            return n,(x,)+t[1:],c,roots
        with patch.object(mod,'_condition_bucket',wrong_table):self.assertEqual(self.read(w,i).status,'refused')
        x=w.revise(add=(self.c.Fact('later','foreign','s0-0','r0','s1-0','new-source'),))
        self.assertEqual(x.scope_versions[p.context],p.scope_version);self.assertEqual(self.read(x,i).status,'refused')
    def test_explicit_residual_width_and_source_update(self):
        w,p,cutset,order=fixture(self.c,11731,4,'k4_tail','filtered')
        invalid=CutsetIntent(p,('x5',),('x0','x1','x2','x3','x4'))
        self.assertEqual(self.read(w,invalid).status,'refused')
        with self.assertRaises(ValueError):CutsetIntent(p,('x0','x1','x2'),('x3','x4','x5'))
        i=CutsetIntent(p,cutset,order,True)
        f=next(f for f in w.facts if f.scope==p.context and f.source=='g0')
        y=w.revise(retract=(f.key,),add=(replace(f,source='new-group'),))
        old=replace(i,pattern=replace(p,generation=y.version));self.assertEqual(self.read(y,old).status,'refused')
        new=replace(old,pattern=replace(old.pattern,scope_version=y.scope_versions[p.context]))
        a=self.read(y,new);self.assertTrue(a.count_independently_verified);self.assertEqual(a.pattern_count,len(raw_oracle(y,new.pattern)[0]))

if __name__=='__main__':unittest.main()
