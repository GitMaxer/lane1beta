import math
import random
import unittest

from tools.probes.zano_research.recurrent_transport import capacity_transport, native_control, chemical_mobility


def chain(n):
    return tuple((min(i+1,n-1),) for i in range(n)), ((1.,),)*n


class TransportTests(unittest.TestCase):
    def test_native_unsaturated(self):
        t,w=chain(9)
        x=(1.,)+(0.,)*8
        for _ in range(20):
            y=capacity_transport(x,t,w)
            for a,b in zip(y.activity,native_control(x,t,w)):
                self.assertAlmostEqual(a,b,places=14)
            self.assertEqual(y.returned,0.)
            x=y.activity

    def test_overload_stays_at_source(self):
        n=32
        t=((0,),)*n
        w=((1.,),)*n
        x=(2.,)*n
        r=.92
        base=native_control(x,t,w,r)
        res=capacity_transport(x,t,w,r)
        self.assertAlmostEqual(sum(res.activity),r*sum(x),places=12)
        self.assertAlmostEqual(res.activity[0],2.)
        self.assertGreater(res.returned,8.)
        self.assertGreater(sum(res.activity),sum(base))
        self.assertAlmostEqual(res.delivered+res.returned,res.offered)

    def test_dead_rows_and_self(self):
        x=[1.,2.]
        res=capacity_transport(x,[[0],[0]],[[1.],[0.]],.7)
        self.assertEqual(res.activity,(.7,1.4))
        self.assertAlmostEqual(res.held_dead_row,.21)
        self.assertEqual(res.offered,0.)
        self.assertAlmostEqual(sum(native_control(x,[[0],[0]],[[1.],[0.]])),1.89)

    def test_duplicate_contacts_are_preserved(self):
        x=(1.,0.)
        t=((1,1),(0,1))
        w=((.25,.75),(0.,1.))
        y=capacity_transport(x,t,w)
        self.assertAlmostEqual(y.activity[1],.105)
        self.assertAlmostEqual(y.activity[0],.595)

    def test_no_mobility_sham(self):
        x=(.2,1.5,2.)
        t,w=chain(3)
        y=capacity_transport(x,t,w,.92,0.)
        self.assertEqual(y.activity,tuple(.92*v for v in x))
        self.assertEqual(y.offered,0.)

    def test_chemistry_changes_mobility_not_mass(self):
        self.assertEqual(chemical_mobility(.5,.3,enabled=True),.15)
        self.assertEqual(chemical_mobility(2.,3.),.15)
        lo=chemical_mobility(0.,0.,enabled=True)
        hi=chemical_mobility(2.,3.,enabled=True)
        self.assertLess(lo,.15)
        self.assertGreater(hi,.45)
        t,w=chain(7)
        x=(1.,)+(0.,)*6
        low=capacity_transport(x,t,w,.7,lo)
        high=capacity_transport(x,t,w,.7,hi)
        self.assertGreater(high.activity[1],low.activity[1])
        self.assertAlmostEqual(sum(high.activity),sum(low.activity),places=14)

    def test_random_invariants_and_permutation(self):
        rng=random.Random(3101)
        for n in (2,8,32,128):
            for _ in range(50):
                t=[tuple(rng.randrange(n) for _ in range(4)) for i in range(n)]
                w=[(.125,.375,.5,0.) if rng.random()>.1 else (0.,)*4 for i in range(n)]
                x=[rng.random()*2 for i in range(n)]
                r=rng.uniform(.35,.92); a=rng.random()
                y=capacity_transport(x,t,w,r,a)
                z=capacity_transport(x,[q[::-1] for q in t],[q[::-1] for q in w],r,a)
                self.assertTrue(all(0<=v<=2 for v in y.activity))
                self.assertAlmostEqual(math.fsum(y.activity),r*math.fsum(x),places=11)
                self.assertAlmostEqual(y.offered,y.delivered+y.returned,places=12)
                for q,v in zip(y.activity,z.activity):
                    self.assertAlmostEqual(q,v,places=13)

    def test_contact_slot_receipts_balance_sources_and_targets(self):
        x=(2.,2.,2.,2.,2.,2.,2.,2.)
        t=((0,0),)*8
        w=((.25,.75),)*8
        r=capacity_transport(x,t,w,.92,capture_contacts=True)
        self.assertEqual(len(r.contacts),14)
        self.assertEqual(len({(q.source,q.slot) for q in r.contacts}),14)
        self.assertGreater(r.returned,0.)
        for q in r.contacts:
            self.assertEqual(q.target,t[q.source][q.slot])
            self.assertAlmostEqual(q.offered,q.delivered+q.returned)
            self.assertGreaterEqual(q.delivered,0.)
        self.assertAlmostEqual(math.fsum(q.delivered for q in r.contacts),r.delivered)
        for i,v in enumerate(x):
            sent=math.fsum(q.delivered for q in r.contacts if q.source==i)
            got=math.fsum(q.delivered for q in r.contacts if q.target==i)
            self.assertAlmostEqual(.92*v-sent+got,r.activity[i])
        self.assertFalse(capacity_transport(x,t,w,.92).contacts)

    def test_no_native_clamp_loss_is_not_equivalence(self):
        x=(2.,1.8,1.9)
        t=((1,),(2,),(0,))
        w=((1.,),)*3
        old=native_control(x,t,w,.92)
        new=capacity_transport(x,t,w,.92,capture_contacts=True)
        self.assertLess(max(old),2.)
        self.assertAlmostEqual(math.fsum(old),new.expected_mass,places=12)
        self.assertAlmostEqual(math.fsum(new.activity),math.fsum(old),places=12)
        self.assertGreater(new.returned,0.)
        # For zonal proposal 1.7751 at node 0, the winner must change.
        self.assertLess(new.activity[0],1.7751)
        self.assertGreater(old[0],1.7751)

    def test_invalid_is_read_only(self):
        t,w=chain(2); x=[1.,0.]
        cases=[([float('nan'),0.],t,w,.7,.15),(x,((2,),(0,)),w,.7,.15),
               (x,t,((.5,),(1.,)),.7,.15),(x,t,w,.93,.15),
               (x,t,w,.7,float('inf')),(x,t,((-1.,),(1.,)),.7,.15)]
        for args in cases:
            with self.assertRaises(ValueError):
                capacity_transport(*args)
        self.assertEqual(x,[1.,0.])


if __name__=="__main__":
    unittest.main()
