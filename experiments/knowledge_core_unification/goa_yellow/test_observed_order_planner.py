"""Fresh heterogeneous order-bound oracle and exact observed count parity."""
import itertools,math,os,random,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .test_observed_treewidth import TOPO
from .test_observed_conjunctive import raw_oracle
from . import observed_order_planner as mod
from .observed_order_planner import PlannedTreewidthIntent,OrderPlannerBudget,read_planned_treewidth_count

def fixture(c,seed,sizes,kind,regime='dense'):
    rng=random.Random(seed);topo,fixed=TOPO[kind]
    assert len(sizes)==len(fixed)
    names=tuple(tuple(f's{j}-{k}' for k in range(n)) for j,n in enumerate(sizes));types=tuple(f'T{j}' for j in range(len(sizes)))
    entities={x:types[j] for j,dom in enumerate(names) for x in dom};roles=[];atoms=[];facts=[]
    for j,(l,r) in enumerate(topo):
        role=f'r{j}';functional=regime in ('functional','conflict') or regime=='filtered' and j%2==0
        roles.append(c.Role(role,types[l],types[r],functional));source='g0' if regime in ('filtered','conflict') and j%2==0 else None
        atoms.append(PatternAtom(f'x{l}',role,f'x{r}',source))
        for k,x in enumerate(names[l]):
            if regime in ('filtered','missing') and k%5==0:continue
            if regime=='complete':degree=sizes[r]
            elif functional:degree=1
            elif regime=='sparse':degree=min(2,sizes[r])
            elif regime=='skew':degree=sizes[r] if k%4==0 else max(1,sizes[r]//3)
            else:degree=max(1,sizes[r]//2)
            targets=sorted(rng.sample(names[r],min(sizes[r],degree)))
            for y in targets:
                facts.append(c.Fact(f'f{j}_{k}_{y}','scope',x,role,y,'g0' if rng.random()<.8 else 'g1'))
            if regime in ('filtered','conflict') and functional and k%4==0 and len(targets)<sizes[r]:
                y=next(t for t in names[r] if t not in targets);facts.append(c.Fact(f'clash{j}_{k}','scope',x,role,y,'g1'))
    rng.shuffle(facts);w=c.Map(entities,tuple(roles),tuple(facts));vs=tuple(PatternVariable(f'x{j}',types[j],names[j]) for j in range(len(sizes)))
    p=PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],vs,tuple(atoms))
    return w,p,tuple(f'x{j}' for j in fixed)

def exhaustive_bound(i,sizes):
    names=tuple(v.name for v in i.variables);index={x:j for j,x in enumerate(names)};base={x:set() for x in names}
    for a in i.atoms:
        if a.left!=a.right:base[a.left].add(a.right);base[a.right].add(a.left)
    best=None
    for order in itertools.permutations(names):
        adj={x:set(v) for x,v in base.items()};cost=bag=msg=0
        for x in order:
            neighbors=tuple(adj[x])
            if len(neighbors)>2:break
            m=math.prod(sizes[y] for y in neighbors);msg+=m;bag+=sizes[x]*m;cost+=m*(1+sizes[x])
            if len(neighbors)==2:
                a,b=neighbors;adj[a].add(b);adj[b].add(a)
            for y in neighbors:adj[y].remove(x)
            del adj[x]
        else:
            key=(cost,tuple(index[x] for x in order))
            if best is None or key<best[0]:best=(key,order,bag,msg)
    return (None,(),None,None) if best is None else (best[0][0],best[1],best[2],best[3])

class TestOrderPlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def read(self,w,i,method='subset_dp',cap=1000000,limits=OrderPlannerBudget()):
        return read_planned_treewidth_count(self.b,w,i,budget=cap,method=method,limits=limits)
    def test_exact_bound_and_count_oracles(self):
        for j,k in enumerate(('path5','star6','articulation','edge_chain','bridge','cycle_tail','repeated_self','triangle','square')):
            n=len(TOPO[k][1]);sizes=tuple(2+(x+j)%4 for x in range(n))
            for regime in ('dense','functional','filtered'):
                w,p,_=fixture(self.c,929211+j,sizes,k,regime);truth,slots=raw_oracle(w,p)
                for criterion in ('declared_bound','arc_bound'):
                    i=PlannedTreewidthIntent(p,'any_width2_order',criterion,True,expand_all=True)
                    r=self.read(w,i)
                    self.assertTrue(r.plan_independently_verified and r.plan.exact_minimum_bound_verified,(k,criterion,r.reason))
                    self.assertTrue(r.count_independently_verified);self.assertEqual((r.pattern_count,r.slots,r.expanded_patterns),(len(truth),slots,truth))
                    self.assertLessEqual(len(r.plan.states),64);self.assertLessEqual(r.plan.transitions,192)
                    domain={x:set(v) for x,v in r.effective_domains}
                    expected=exhaustive_bound(p,{x:len(v) for x,v in domain.items()})
                    self.assertEqual((r.plan.structural_bound,r.plan.order,r.plan.bag_assignment_bound,r.plan.message_cell_bound),expected)
                    self.assertLessEqual(r.message_cells,r.plan.message_cell_bound)
                    for x in truth:
                        self.assertTrue(all(v in domain[p.variables[k].name] for k,v in enumerate(x.subjects)))
                    for method in ('min_bag','min_fill'):
                        a=self.read(w,i,method)
                        self.assertTrue(a.plan_independently_verified and a.count_independently_verified)
                        self.assertFalse(a.plan.exact_minimum_bound_verified)
                        self.assertGreaterEqual(a.plan.structural_bound,r.plan.structural_bound)
                        self.assertEqual(a.expanded_patterns,truth)
    def test_no_width2_order_and_caps(self):
        w,p,_=fixture(self.c,73102,(3,4,5,6),'k4','dense');i=PlannedTreewidthIntent(p,'any_width2_order')
        r=self.read(w,i);self.assertTrue(r.plan_independently_verified and r.plan.exact_minimum_bound_verified)
        self.assertFalse(r.plan.feasible or r.count_independently_verified);self.assertEqual(r.status,'no_width2_order')
        self.assertEqual(exhaustive_bound(p,{v.name:len(v.subjects) for v in p.variables})[0],None)
        w,p,_=fixture(self.c,73110,(3,4,5,6,7,8),'edge_chain','complete');i=PlannedTreewidthIntent(p,'any_width2_order','declared_bound')
        a=self.read(w,i);self.assertTrue(a.count_independently_verified)
        for limits in (OrderPlannerBudget(max_states=63),OrderPlannerBudget(max_transitions=191)):
            r=self.read(w,i,limits=limits);self.assertFalse(r.plan_independently_verified)
        for cap in (0,1,1000,a.work_units-1,a.work_units):
            r=self.read(w,i,cap=cap);self.assertLessEqual(r.work_units,cap)
            if r.count_independently_verified:self.assertEqual(r.pattern_count,a.pattern_count)
            else:self.assertFalse(r.tables or r.current_edges or r.selected or r.expanded_patterns)
        p0=replace(i,plan_only=True);r=self.read(w,p0)
        self.assertTrue(r.plan_independently_verified);self.assertFalse(r.count_independently_verified)
    def test_tampered_dp_and_arc_state_refusal(self):
        w,p,_=fixture(self.c,19231,(4,5,6,7,8),'articulation','dense');i=PlannedTreewidthIntent(p,'any_width2_order','arc_bound')
        orig=mod._dp
        def wrong(i,names,adj,sizes,b,m,independent=False):
            states,transitions=orig(i,names,adj,sizes,b,m,independent)
            if not independent:states=(replace(states[0],remaining_structural_bound=states[0].remaining_structural_bound+1),)+states[1:]
            return states,transitions
        with patch.object(mod,'_dp',wrong):self.assertEqual(self.read(w,i).status,'refused')
        orig_arc=mod._arc_producer
        def prune(*args):
            d=orig_arc(*args);x=next(k for k in d if d[k]);d[x].pop();return d
        with patch.object(mod,'_arc_producer',prune):self.assertEqual(self.read(w,i).status,'refused')
    def test_current_source_and_explicit_authorization(self):
        w,p,_=fixture(self.c,27231,(4,5,6,7,8),'articulation','filtered')
        with self.assertRaises(ValueError):PlannedTreewidthIntent(p,'auto')
        i=PlannedTreewidthIntent(p,'any_width2_order','arc_bound')
        f=next(f for f in w.facts if f.scope==p.context and f.source=='g0')
        y=w.revise(retract=(f.key,),add=(replace(f,source='new-group'),))
        old=replace(i,pattern=replace(p,generation=y.version))
        self.assertEqual(self.read(y,old).status,'refused')
        current=replace(old,pattern=replace(old.pattern,scope_version=y.scope_versions[p.context]))
        a=self.read(y,current);self.assertTrue(a.count_independently_verified)
        self.assertEqual(a.pattern_count,len(raw_oracle(y,current.pattern)[0]))
if __name__=='__main__':unittest.main()
