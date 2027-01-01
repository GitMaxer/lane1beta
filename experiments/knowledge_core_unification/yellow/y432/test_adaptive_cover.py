import unittest
from itertools import combinations
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.yellow.y425.zone_activation import Topology, Chemistry
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y428.routed_resonance import JoinPin,PhysicalMap
from experiments.knowledge_core_unification.hkb.bound_world import world, HOME, record
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory
from .adaptive_cover import *


def observations(m,ids):
    return tuple(Observation(QualifiedPacket.issue(m,(*HOME,'sense','agent',who,'patient')),m,'group-'+who) for who in ids)


def custom(rows):
    body=KnowledgeBody('cover-experiment',[*rows,'sensor'],{'sense':('agent','patient')})
    for who,indices in rows.items():record(body,'event-'+who,who,{i:(1.,0.,0.) for i in indices})
    return Memory.acquire(body,('sense',),seed=27509)

class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        w=world(37501,12);cls.m=Memory.acquire(w.body,('sense',),seed=27501)
        cls.obs=observations(cls.m,sorted(w.states));cls.q=cls.obs[0].qualified
    def setUp(self):
        self.h=np.arange(64,dtype=np.float64);self.h[0]=-0.;self.h.flags.writeable=False
        self.mp=PhysicalMap.contiguous()
        self.top=Topology('geom-8',(1,2,1,1,1,2,2,1),((0,1,1),(3,4,1),(4,6,2),(6,7,1)))
        self.pin=JoinPin.capture(self.h,self.q,self.m,self.mp,self.top)
        self.edges=((3,4),(4,6),(6,7));self.cal=self.obs[1:9]
    def go(self,**kw):
        args=dict(h=self.h,qualified=self.q,memory=self.m,pin=self.pin,physical_map=self.mp,topology=self.top,cal=self.cal,chemistry=Chemistry(1,0),budget=self.top.full_cost,permitted_edges=self.edges)
        args.update(kw);return search_cover(**args)
    def oracle(self,budget,chem):
        budget=min(budget,self.top.full_cost*chem.ceiling()//512)
        out=[];q=self.q.field_mask;zfac=self.mp.zone_facets;cal=[o.qualified.field_mask for o in self.cal]
        for nz in range(1,9):
            for z in combinations(range(8),nz):
                fs={i for j in z for i in zfac[j]}
                if any(q>>i&1 and i not in fs for i in range(64)):continue
                for ne in range(len(self.edges)+1):
                    for e in combinations(self.edges,ne):
                        if any(a not in z or b not in z for a,b in e):continue
                        cost=sum(self.top.zone_cost[i] for i in z)+sum(c for a,b,c in self.top.edge_cost if (a,b) in e)
                        if cost>budget:continue
                        support=sum(bool(mask>>i&1) for i in fs for mask in cal)
                        eco=sum(any(mask>>i&1 for i in zfac[a]) and any(mask>>i&1 for i in zfac[b]) for a,b in e for mask in cal)
                        out.append((support+eco-cost,cost,z,e,support,eco))
        return sorted(out,key=lambda v:(-v[0],v[1],v[2],v[3]))
    def test_exact_oracle_all_budget_chemistry(self):
        before=self.h.tobytes();packet=self.q.packet.payload
        for budget in range(self.top.full_cost+1):
            for chem in (Chemistry(1,0),Chemistry(.5,0),Chemistry(.1,0)):
                r=self.go(budget=budget,chemistry=chem);expected=self.oracle(budget,chem)
                self.assertEqual(len(expected),r.feasible_count);self.assertEqual(r.omitted_count,max(0,len(expected)-64))
                observed=[(c.objective,c.cost,c.hypothesis.zones,c.hypothesis.edges,c.expected_support_count,c.edge_coactivation_count) for c in r.candidates]
                self.assertEqual(observed, expected[:64]);self.assertEqual(r.minimum_cost,5)
                if len(expected)<2 or expected[0][0]==expected[1][0]:self.assertIsNone(r.winner)
                else:self.assertEqual(r.winner,r.candidates[0])
        self.assertEqual(before,self.h.tobytes());self.assertEqual(packet,self.q.packet.payload)
    def test_disjoint_cal_and_graph_negative(self):
        for cal in (self.cal+(self.obs[0],),self.cal+(self.cal[0],),self.cal[:-1]+(replace(self.cal[-1],group=self.cal[0].group),)):
            with self.assertRaises(ValueError):self.go(cal=cal)
        with self.assertRaises(ValueError):self.go(permitted_edges=((0,7),))
        with self.assertRaises(ValueError):self.go(required_mask=1<<27)
        with self.assertRaises(ValueError):self.go(pin=replace(self.pin,generation='b'*64))
        with self.assertRaises(ValueError):self.go(physical_map=replace(self.mp,identity='new'))
    def test_truncation_and_default_no_logical_edges(self):
        r=self.go(max_candidates=2)
        self.assertGreater(r.omitted_count,0);self.assertEqual(len(r.candidates),2)
        self.assertEqual(r.winner,self.go().winner)
        r=self.go(permitted_edges=())
        self.assertTrue(all(not c.hypothesis.edges for c in r.candidates))
    def test_repartition_positive_and_map_pin_invalidation(self):
        fit={f'f{i}':v for i,v in enumerate(((0,9),(8,1),(0,10),(8,2)))}
        cal={f'c{i}':v for i,v in enumerate(((0,9),(8,1),(0,10),(8,2)))}
        m=custom(dict(fit,**cal,**{'held':(0,9)}));f=observations(m,fit);c=observations(m,cal);q=observations(m,['held'])[0].qualified
        top=Topology('equal',(1,)*8,())
        r=revise_map(self.mp,top,f,c,context='north')
        self.assertEqual(r.status,'proposed');self.assertEqual(r.swapped,(0,1,0,8));self.assertEqual((sum(r.fit_before),sum(r.fit_after),sum(r.cal_before),sum(r.cal_after)),(8,4,8,4))
        self.assertEqual(r.evaluated,768);self.assertEqual(r.proposed.facet_cells,self.mp.facet_cells)
        self.assertNotEqual(r.parent_sha,r.proposed.digest());self.assertEqual(touched_zones(r.proposed,q.field_mask),(1,))
        pin=JoinPin.capture(self.h,q,m,self.mp,top)
        with self.assertRaises(ValueError):search_cover(self.h,q,m,pin,r.proposed,top,c,Chemistry(1,0),budget=8)
    def test_repartition_cal_regression_and_fit_tie(self):
        fit={f'f{i}':v for i,v in enumerate(((0,9),(8,1),(0,10),(8,2)))}
        cal={f'c{i}':v for i,v in enumerate(((0,1),(8,9),(0,2),(8,10)))}
        m=custom(dict(fit,**cal));f=observations(m,fit);c=observations(m,cal)
        top=Topology('equal',(1,)*8,())
        r=revise_map(self.mp,top,f,c,context='north');self.assertEqual(r.status,'cal_refused');self.assertEqual(r.proposed,self.mp)
        with self.assertRaises(ValueError):revise_map(self.mp,top,f,f,context='north')
        # Actual bound-world cohort may produce equally good filler swaps. No
        # CAL tie-break or arbitrary change should be performed.
        r=revise_map(self.mp,top,self.obs[:4],self.obs[4:8],context='north')
        self.assertEqual(r.status,'fit_tie');self.assertEqual(r.proposed,self.mp)
        self.assertEqual(self.go(cost_penalty=0).status,'ambiguous')
    def test_revoked_cal_source(self):
        m=custom({f'c{i}':(i,i+8) for i in range(4)})
        c=observations(m,[f'c{i}' for i in range(4)])
        m.owner.revoke(c[0].qualified.pins[0]);self.assertFalse(m.current())
        with self.assertRaises(ValueError):observed_masks(c,'north')
if __name__=='__main__':unittest.main()
