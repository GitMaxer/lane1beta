"""RFC13 regression: derived index, exact risk lower bound, measured budgets."""
import heapq
import math
from types import MappingProxyType
import unittest
from unittest.mock import patch
import numpy as np
from affordance_audit import make_world,dataset
from planning_audit import learn
from predictive_affordance import AffordanceBank
from experience_acquisition import TicketRiskPlanner
from mission_foraging import PersistentContextLearner,OutcomeMemory,RiskSnapshot
from recurrent_planning import EvidenceLedger,GeometricPlanner,SearchBudget,EdgeReceipt
from geometric_credit import FiberMemory,FiberSnapshot,HISTORY,route_code,_unit,_dot
from structural_compression import IncrementalFiberMemory,ExactRiskBound,RiskCertifiedPlanner


class StructuralCompressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.u,cls.frame,cls.bank=learn(137)
        parts=[dataset(137,310+100*i,n,"rfc13-test:"+str(i),cls.m,cls.u,cls.frame,cls.bank)[0]
               for i,n in enumerate((12,6,6))]
        cls.seed=AffordanceBank.fit(cls.bank,*parts,min_bin=8,min_worlds=2)

    def setup_world(self):
        c,_,cue,_=make_world(137,93000,"rfc13-unit",self.m,self.u,self.frame,self.bank)
        L=PersistentContextLearner(self.bank,self.seed);M=OutcomeMemory();l=EvidenceLedger(c);t=L.begin(c,l,cue);s=M.begin(t,l)
        return c,l,t,s

    def test_incremental_append_evict_and_immutable_prior(self):
        base=FiberMemory("pin");idx=IncrementalFiberMemory("pin")
        rng=np.random.default_rng(77)
        for i in range(HISTORY+25):
            batch={("link",int(k)):(float(i),) for k in rng.choice(40,12,replace=False)}
            batch.update({("route",i%4,0,0,"A",str(j)):(float(i),) for j in range(i%5)})
            old=dict(idx._index);oldview=MappingProxyType(idx._index);oldroute=MappingProxyType(idx._routes);route=dict(oldroute)
            evict=base.batches[0] if len(base.batches)==HISTORY else None
            base.batches.append(batch);idx.batches.append(batch);idx._commit_index(batch,evict)
            expected=IncrementalFiberMemory.from_memory(base)
            self.assertEqual(idx._index,expected._index);self.assertEqual(idx._routes,expected._routes)
            self.assertEqual(dict(oldview),old);self.assertEqual(dict(oldroute),route)
        self.assertEqual(len(idx.batches),HISTORY);self.assertGreater(idx.row_updates,0)
        self.assertGreater(idx.entry_copies,0)

    @staticmethod
    def forward(planner,l,start,goal,penalty):
        d={start:0.};heap=[(0.,start)]
        while heap:
            cost,x=heapq.heappop(heap)
            if x==goal:return cost
            if cost!=d[x]:continue
            for e in planner._edges(l,x,True):
                u=e.evidence!="observed"
                q=cost+planner.catalog.costs[e.relation]+(penalty+planner.risks[e.source,e.relation] if u else 0.)
                if q<d.get(e.destination,math.inf):d[e.destination]=q;heapq.heappush(heap,(q,e.destination))
        return math.inf

    def test_exact_reverse_bound_matches_forward_and_updates_after_receipt(self):
        c,l,t,s=self.setup_world();p=TicketRiskPlanner(c,t);goal=c.ids[-1];bound=ExactRiskBound()
        self.assertEqual(bound.distances(p,l,goal,1,.75),({},0,False))
        h,scans,hit=bound.distances(p,l,goal,10000,.75)
        self.assertFalse(hit);self.assertGreater(scans,0);self.assertLessEqual(scans,2*len(c.proposals))
        for a in c.ids:self.assertAlmostEqual(h.get(a,math.inf),self.forward(p,l,a,goal,.75))
        h2,scans,hit=bound.distances(p,l,goal,0,.75);self.assertIs(h,h2);self.assertTrue(hit);self.assertEqual(scans,0)
        edge=next(e for a in c.ids for e in p._edges(l,a,True))
        l.record(EdgeReceipt(c.scope,"block","observer",edge.source,edge.relation,edge.source,"blocked",
                             kind="independent_inspection"))
        h3,scans,hit=bound.distances(p,l,goal,10000,.75)
        self.assertFalse(hit);self.assertGreater(scans,0)
        for a in c.ids:self.assertAlmostEqual(h3.get(a,math.inf),self.forward(p,l,a,goal,.75))
        other=EvidenceLedger(c)
        _,_,hit=bound.distances(p,other,goal,10000,.75);self.assertFalse(hit)

    def test_certified_route_budget_and_cost(self):
        c,l,t,s=self.setup_world();g=GeometricPlanner(c)
        for a in c.ids:
            for z in c.ids:
                r=g.search(l,a,z,alternatives=1)
                if r.hypotheses and len(r.hypotheses[0].edges)==2 and r.hypotheses[0].integration.prefix==2:
                    path=r.hypotheses[0];break
            else:continue
            break
        rc=route_code(t,a,z);goal=_unit(c.anchor(z));key=("route",rc[0],0,0)+path.relations
        v=rc[1:]+tuple(q for e in path.edges for q in (
            _dot(_unit(c.anchor(e.source)),_unit(c.anchor(e.destination))),
            _dot(_unit(c.anchor(e.source)),goal),_dot(_unit(c.anchor(e.destination)),goal)))
        fib=FiberSnapshot(MappingProxyType({key:(v,)*4}),MappingProxyType({rc[0]:(key,)}),1)
        planner=RiskCertifiedPlanner(c,t,s,fib,route=True,max_events=0)
        planner.risks=MappingProxyType({k:0. for k in c.proposals})
        with patch.object(RiskSnapshot,"failure",return_value=(.1,True)):
            r=planner.search(l,a,z,alternatives=1)
        self.assertEqual(planner.route_hits,1);self.assertEqual(planner.certified_bounds,1)
        self.assertEqual(r.hypotheses[0].relations,path.relations)
        self.assertAlmostEqual(r.hypotheses[0].cost,self.forward(planner,l,a,z,.75))
        self.assertGreater(r.potential_scans,0);self.assertEqual(l.version,0)
        # A route with excess risk cost is not certified just because its
        # energy meets the old lower bound.
        ok,_,_=planner._route_bound(l,a,z,10000,True,path.energy,path.unknown,100.,.75)
        self.assertFalse(ok)
        q=RiskCertifiedPlanner(c,t,s,fib,route=True,max_events=0);q.risks=planner.risks
        with patch.object(RiskSnapshot,"failure",return_value=(.1,True)):
            r=q.search(l,a,z,alternatives=1,budget=SearchBudget(max_potential_scans=1))
        self.assertEqual(q.route_hits,0);self.assertLessEqual(r.potential_scans,1)
