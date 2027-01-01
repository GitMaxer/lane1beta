import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.yellow.y425.zone_activation import Topology,Hypothesis,Evidence,Chemistry,Temperature,fingerprint
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import world, HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from .routed_resonance import JoinPin,PhysicalMap,route_packet

class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w=world(37501,12);cls.m=Memory.acquire(cls.w.body,('sense',),seed=27501)
        cls.key=(*HOME,'sense','agent',sorted(cls.w.states)[0],'patient')
        cls.q=QualifiedPacket.issue(cls.m,cls.key)
    def setUp(self):
        self.h=np.arange(64,dtype=np.float32);self.h[0]=-0.
        self.h.flags.writeable=False
        self.mp=PhysicalMap.contiguous()
        self.top=Topology('geom-8',(1,)*8,((3,4,1),(6,7,1)))
        self.full=Hypothesis('full',(3,4,6,7),((3,4),(6,7)))
        self.small=Hypothesis('small',(3,))
        self.null=Hypothesis('null',(0,))
        self.hyp=(self.full,self.null)
        self.ev=Evidence(self.q.packet.source_pin,self.q.address[1],self.top.identity,fingerprint(self.h),self.q.epoch,(-4.,-4.,-4.,8.,8.,-4.,8.,8.),(8.,8.),'unique')
        self.cal=Temperature(self.q.address[1],1.,tuple('cal-'+str(i) for i in range(8)),.3)
        self.pin=JoinPin.capture(self.h,self.q,self.m,self.mp,self.top)
    def go(self,**kw):
        args=dict(h=self.h,qualified=self.q,memory=self.m,pin=self.pin,physical_map=self.mp,topology=self.top,hypotheses=self.hyp,evidence=self.ev,chemistry=Chemistry(1,0),calibration=self.cal,budget=self.top.full_cost,dose=.082)
        args.update(kw);return route_packet(**args)
    def check_drive(self, r, mp, q, dose):
        self.assertEqual(r.status,'admitted');self.assertEqual(r.omitted_facets,());self.assertIsNone(r.diagnostic_drive)
        self.assertAlmostEqual(r.drive.sum(),dose);self.assertFalse(r.drive.flags.writeable)
        self.assertEqual(r.drive.shape,(2,128));self.assertFalse(q.packet.h().flags.writeable)
        recovered=np.array([r.drive.ravel()[list(cells)] for cells in mp.facet_cells])
        source=q.packet.h();np.testing.assert_array_equal(recovered>0,source>0)
        # independently calculate expected endpoint-adjusted weights; no derived edge stimulus
        gains=np.array(r.decision.chosen.zone_weight)
        for (a,b),alpha in zip(self.top.edges,r.decision.chosen.edge_weight):gains[[a,b]]+=alpha/2
        w=np.zeros((64,4))
        for j,fs in enumerate(mp.zone_facets):w[list(fs)]=source[list(fs)]*gains[j]
        np.testing.assert_array_equal(recovered,(w/w.sum())*dose)
    def test_exact_native_shape_and_signed_zero(self):
        for dtype in (np.float32,np.float64):
            for shape in ((64,),(8,8)):
                h=np.arange(64,dtype=dtype).reshape(shape);h.flat[0]=-0.;h.flags.writeable=False
                before=h.tobytes(); packet=self.q.packet.payload
                pin=JoinPin.capture(h,self.q,self.m,self.mp,self.top)
                r=self.go(h=h,pin=pin,evidence=replace(self.ev,h_sha=fingerprint(h)))
                self.assertEqual(h.tobytes(),before);self.assertEqual(self.q.packet.payload,packet)
                self.check_drive(r,self.mp,self.q,.082)
                self.assertEqual(self.q.validate(self.m),self.q.packet)
    def test_map_explicit_nontrivial_permutation(self):
        cells=tuple(tuple(reversed(row)) for row in self.mp.facet_cells)
        mp=PhysicalMap('reverse-channels',self.mp.zone_facets,cells)
        pin=JoinPin.capture(self.h,self.q,self.m,mp,self.top)
        self.check_drive(self.go(physical_map=mp,pin=pin),mp,self.q,.082)
        with self.assertRaises(ValueError):self.go(physical_map=mp)
        with self.assertRaises(ValueError):PhysicalMap('bad',self.mp.zone_facets,((0,0,1,2),)+cells[1:])
    def test_required_omission_partial_diagnostic_no_native_drive(self):
        r=self.go(hypotheses=(self.small,self.null))
        self.assertEqual(r.status,'diagnostic');self.assertEqual(r.reason,'required_support_lost')
        self.assertEqual(r.omitted_facets,(35,50,62));self.assertIsNone(r.drive);self.assertAlmostEqual(r.diagnostic_drive.sum(),.082)
        r=self.go(hypotheses=(self.small,self.null),required_mask=1<<27)
        self.assertEqual(r.reason,'partial_diagnostic_only');self.assertIsNone(r.drive)
        with self.assertRaises(ValueError):self.go(required_mask=1)
    def test_stale_bad_generation_and_pins(self):
        for pin in (replace(self.pin,generation='b'*64),replace(self.pin,owner='other'),replace(self.pin,epoch=self.pin.epoch+1),replace(self.pin,pins=()),replace(self.pin,packet_sha='a'*64),replace(self.pin,address=(*HOME,'sense','agent','unknown','patient'))):
            with self.assertRaises(ValueError):self.go(pin=pin)
        for q in (replace(self.q,generation='b'*64),replace(self.q,pins=()),replace(self.q,packet=replace(self.q.packet,payload=b'0'*2048))):
            with self.assertRaises(ValueError):self.go(qualified=q)
        for ev in (replace(self.ev,source='bad'),replace(self.ev,generation=self.q.epoch+1),replace(self.ev,context='bad'),replace(self.ev,status='ambiguous'),replace(self.ev,status='qualified')):
            r=self.go(evidence=ev);self.assertIsNone(r.drive);self.assertEqual(r.status,'abstain')
        with self.assertRaises(ValueError):self.go(topology=replace(self.top,zone_cost=(2,)*8))
        w=world(37503,12);m=Memory.acquire(w.body,('sense',),seed=27501)
        with self.assertRaises(ValueError):self.go(memory=m)
        q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'))
        pin=JoinPin.capture(self.h,q,m,self.mp,self.top)
        w.body.revoke(q.pins[0]);self.assertFalse(m.current())
        with self.assertRaises(ValueError):self.go(qualified=q,memory=m,pin=pin)
        with self.assertRaises(ValueError):self.go(qualified=q,memory=m.refresh(),pin=pin)
    def test_same_generation_clone_is_not_same_live_owner(self):
        w=world(37501,12);m=Memory.acquire(w.body,('sense',),seed=27501)
        self.assertEqual(self.m.generation,m.generation)
        self.assertEqual(self.q,QualifiedPacket.issue(m,self.key))
        # Y427 receipt alone is content-equal across cloned owners; pin live owner.
        self.assertIsNot(self.m.owner,m.owner)
        with self.assertRaises(ValueError):self.go(memory=m)
    def test_ties_nan_and_strict_dose(self):
        r=self.go(evidence=replace(self.ev,zone=(0.,)*8,edge=(0.,)*2),cost_penalty=0,min_probability=0,min_margin=0)
        self.assertEqual(r.status,'abstain');self.assertIsNone(r.drive);self.assertIsNone(r.diagnostic_drive)
        for dose in (0,-1.,np.nan,np.inf):
            with self.assertRaises(ValueError):self.go(dose=dose)
        with self.assertRaises(ValueError):self.go(evidence=replace(self.ev,zone=(np.nan,)*8))
        h=self.h.copy();h[0]=np.nan
        with self.assertRaises(ValueError):self.go(h=h)
    def test_low_budget_negative(self):
        self.assertIsNone(self.go(chemistry=Chemistry(.1,0)).drive)
        r=self.go(budget=1);self.assertEqual(r.status,'abstain');self.assertIsNone(r.drive)

if __name__=='__main__':unittest.main()
