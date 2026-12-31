import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import world,calibration,report,record,read_packet,HOME,PATHS,target
from ..hkb.contract import Query,LABELS,decode,encode
from ..hkb.superposition import Memory,address,values
from ..hkb.trajectory import freeze,travel as reference
from ..hkb.lattice import Field
from .memory import TangentMemory,TangentPage,design
from .plan import PagePlan,read_batch
from .trajectory import travel,lift,step,components

def key(packet):return address(Query.parse(packet))
def check_field(a,b):
    if a.mask!=b.mask:raise AssertionError((a.mask,b.mask))
    np.testing.assert_allclose(values(a),values(b),atol=1e-10,rtol=0)

class TangentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b,cls.maps,_=calibration(9541)
        cls.theta=freeze(b,HOME,("a","b"))
    def test_capacity_exact_and_masks(self):
        for width in (256,512):
            w=world(9541,32)
            m=TangentMemory.acquire(w.body,("sense",),width=width,seed=9541)
            old=Memory.acquire(w.body,("sense",),width=width,seed=9541)
            self.assertLess(m.allocation()["payload"],old.allocation()["payload"])
            for p in m.pages:
                self.assertFalse(p.vector.flags.writeable)
                self.assertEqual(set(vars(p.slots[0])),{"key","mask","proof"})
            for packet in w.queries.values():
                k=key(packet);status,f=m.recover(k)
                self.assertEqual(status,"recovered")
                check_field(f,old.recover(k)[1])
    def test_same_layout_local_delta_and_frozen_parameters(self):
        w=world(9541,32);q=w.queries["held-0"];k=key(q);p=PATHS[0]
        m=TangentMemory.acquire(w.body,("sense",),seed=9541)
        plans=tuple(PagePlan.compile(m,p) for p in m.pages)
        keys=tuple(key(x) for x in w.queries.values());pre=read_batch(m,keys,plans)
        t0=travel(m,self.theta,q,p);theta=self.theta.digest
        oldpages=m.pages
        state={i:tuple(np.roll(v,1)) for i,v in w.states["held-0"].items()}
        record(w.body,"obs-held-0","held-0",state,1)
        self.assertEqual(m.recover(k)[0],"stale")
        n=m.refresh()
        self.assertEqual(self.theta.digest,theta)
        self.assertNotEqual(n.generation,m.generation)
        self.assertEqual(sum(u[0]=="local_delta" for u in n.updates),1)
        self.assertEqual(sum(u[1] for u in n.updates),1)
        self.assertEqual(sum(a is b for a,b in zip(oldpages,n.pages)),len(oldpages)-1)
        self.assertEqual(tuple(p.pin for p in plans),tuple(PagePlan.compile(n,p).pin for p in n.pages))
        after=read_batch(n,keys,plans)
        for k2 in keys:
            self.assertEqual(after[k2][0],"recovered")
            if k!=k2:check_field(pre[k2][1],after[k2][1])
        t=travel(n,self.theta,q,p)
        self.assertEqual(t.status,"inferred");self.assertNotEqual(t0.inferred,t.inferred)
        result=dict(t.inferred)
        for i,v in target(state,p,self.maps).items():np.testing.assert_allclose(result[LABELS[i]],v,atol=1e-10)
    def test_conflict_revoke_and_stale(self):
        w=world(9541,4);q=w.queries["held-0"]
        m=TangentMemory.acquire(w.body,("sense",))
        state={i:tuple(np.roll(v,1)) for i,v in w.states["held-0"].items()}
        w.body.write(report("obs-held-0","red","held-0",state,1),expected_prior=0)
        self.assertEqual(travel(m,self.theta,q,PATHS[0]).status,"stale")
        n=m.refresh();t=travel(n,self.theta,q,PATHS[0]);self.assertEqual(t.status,"disputed_field")
        self.assertFalse(t.inferred)
        pin=w.body.write(report("obs-held-0","blue","held-0",state,1),expected_prior=0).receipt
        n=n.refresh();self.assertEqual(travel(n,self.theta,q,PATHS[0]).status,"inferred")
        w.body.revoke(pin)
        n=n.refresh();self.assertNotEqual(travel(n,self.theta,q,PATHS[0]).status,"inferred")
    def test_fractured_page_and_plan_reject(self):
        w=world(9541,16);q=w.queries["held-0"];k=key(q)
        m=TangentMemory.acquire(w.body,("sense",));page=m.pages[0]
        plan=PagePlan.compile(m,page)
        altered=replace(m,pages=(TangentPage(page.slots,bytes(len(page.signal))),))
        self.assertEqual(altered.recover(k)[0],"interference")
        self.assertEqual(plan.recover(altered,altered.pages[0])[0],"interference")
        bad=replace(plan,dual=bytes(len(plan.dual)))
        self.assertEqual(bad.recover(m,page)[0],"bad_plan")
        fake=replace(page,signal=bytes(len(page.signal)))
        self.assertEqual(plan.recover(m,fake)[0],"stale_layout")
    def test_known_centroid_not_unknown_and_inverse(self):
        i=self.theta.laws[0].source[0]//3
        f=Field(((i,0,(1/3,1/3,1/3)),))
        z,mask=lift(f,256)
        self.assertLess(np.linalg.norm(z),1e-14)
        self.assertEqual(len(components(z,mask)),1)
        self.assertFalse(components(z,0))
        out=step(z,mask,self.theta.laws[0],256)
        self.assertIsNotNone(out);self.assertEqual(out[1].bit_count(),1)
        back=step(*out,self.theta.laws[0],256,inverse=True)
        self.assertEqual(back[1],mask)
        np.testing.assert_allclose(back[0],z,atol=1e-12)
    def test_full_mixtures_and_order(self):
        w=world(9541,8)
        m=TangentMemory.acquire(w.body,("sense",));old=Memory.acquire(w.body,("sense",))
        for q in w.queries.values():
            for path in PATHS:
                for inv in (False,True):
                    a=travel(m,self.theta,q,path,inverse=inv);b=reference(old,self.theta,q,path,inverse=inv)
                    self.assertEqual(a.status,b.status)
                    self.assertEqual([x for x,v in a.inferred],[x for x,v in b.inferred])
                    np.testing.assert_allclose([v for x,v in a.inferred],[v for x,v in b.inferred],atol=1e-10,rtol=0)
                    self.assertFalse(a.execution_permitted)
    def test_same_value_revision_and_repeated_delta(self):
        w=world(9541,16);q=w.queries["held-0"];k=key(q)
        m=TangentMemory.acquire(w.body,("sense",));old=m.recover(k)[1]
        record(w.body,"obs-held-0","held-0",w.states["held-0"],1)
        n=m.refresh();self.assertNotEqual(n.generation,m.generation)
        check_field(n.recover(k)[1],old)
        self.assertEqual(n.updates[0][:2],("local_delta",0))
        for rev in range(2,17):
            state={i:tuple(np.roll(v,rev%3)) for i,v in w.states["held-0"].items()}
            record(w.body,"obs-held-0","held-0",state,rev)
            n=n.refresh()
            ref=TangentMemory.acquire(w.body,("sense",))
            for pkt in w.queries.values():check_field(n.recover(key(pkt))[1],ref.recover(key(pkt))[1])

if __name__=="__main__":unittest.main()
