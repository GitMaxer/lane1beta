import unittest
from dataclasses import replace
import numpy as np
from .affine_capacity import AffineMemory
from .bound_world import world,record,report,read_packet,HOME
from .contract import Query
from .joint import factual
from .superposition import address,values,_probe,Memory,Slot
from .hybrid_pages import HybridMemory,_digest,HybridPage,_build
from .lattice import Field


class HybridTests(unittest.TestCase):
    def test_exact_factual_and_missing(self):
        for width in (256,512):
            w=world(17383,12,reserved=('unseen',))
            m=HybridMemory.acquire(w.body,('sense',),width=width)
            self.assertTrue(m.content_current())
            for who,q in w.queries.items():
                k=address(Query.parse(q));status,p=m.recover(k)
                self.assertEqual(status,'recovered')
                np.testing.assert_allclose(values(p),values(factual(w.body,_probe(k)).paired),atol=1e-8)
            k=address(Query.parse(w.queries['held-0']))
            self.assertEqual(m.recover((*k[:5],'unseen',k[-1]))[0],'missing')
            self.assertEqual(m.recover((k[0],'wrong',*k[2:]))[0],'missing')

    def test_current_recovery_with_rehashed_tamper(self):
        w=world(17389,12)
        m=HybridMemory.acquire(w.body,('sense',))
        first=m.blocks[0];bad=np.frombuffer(first.signal,'<f8').copy();bad[0]+=.01
        blocks=(replace(first,signal=bad.astype('<f8').tobytes()),*m.blocks[1:])
        fake=replace(m,blocks=blocks,generation=_digest(m,blocks))
        self.assertTrue(fake.content_current())
        self.assertEqual(fake.recover(first.slots[0].key)[0],'interference')
        fixed=fake.refresh()
        self.assertEqual(fixed.recover(first.slots[0].key)[0],'recovered')
        self.assertEqual(fixed.generation,m.generation)
        corrupt=replace(m,blocks=blocks)
        self.assertFalse(corrupt.content_current())
        with self.assertRaises(ValueError):corrupt.refresh()

    def test_local_update_retention(self):
        from .hybrid_benchmark import make,key,flat
        b,states,places,receipts=make(17401)
        m=HybridMemory.acquire(b,('sense',))
        target=key('held-0',places['held-0']);new=key('new',HOME)
        old=factual(b,_probe(target)).paired
        state={i:tuple(reversed(p)) for i,p in states['held-0'].items()}
        record(b,'obs-held-0','held-0',state,revision=1,place=places['held-0'])
        record(b,'obs-new','new',states['held-1'],place=HOME)
        self.assertEqual(m.recover(target)[0],'stale')
        n=m.refresh()
        self.assertEqual(n.recover(new)[0],'recovered')
        self.assertGreater(float(np.max(np.abs(values(n.recover(target)[1])-values(old)))),1e-8)
        self.assertGreaterEqual(sum(any(x is y for y in m.blocks) for x in n.blocks),2)
        for who in states:
            k=key(who,places[who]);status,f=n.recover(k)
            self.assertEqual(status,'recovered')
            np.testing.assert_allclose(values(f),values(factual(b,_probe(k)).paired),atol=1e-8)
        for r in receipts['held-1']:b.revoke(r)
        self.assertEqual(n.refresh().recover(key('held-1',places['held-1']))[0],'missing')

    def test_read_frame_keeps_channels_and_source_separate(self):
        w=world(18301,2);m=HybridMemory.acquire(w.body,('sense',));q=w.queries['held-0']
        frame=m.read_frame(q)
        self.assertEqual(frame['status'],'recovered')
        self.assertFalse(frame['execution_permitted'])
        self.assertIsNone(frame['confidence'])
        self.assertEqual(len(frame['levels']),4)
        self.assertEqual(len(frame['relations']),4)
        self.assertTrue(frame['source']['pins'])
        refused=m.read_frame(read_packet('held-0',uncertain=True))
        self.assertEqual(refused['status'],'uncertain')
        self.assertIsNone(refused['source'])
        self.assertFalse(refused['relations'])

    def test_conflicting_source_does_not_average(self):
        w=world(18301,2)
        who='held-0';k=address(Query.parse(w.queries[who]));m=HybridMemory.acquire(w.body,('sense',))
        state=dict(w.states[who]);i=next(iter(state));original=state[i]
        state[i]=(1.,0.,0.) if original[0]<.99 else (0.,1.,0.)
        w.body.write(report('obs-'+who,'red',who,state,revision=1),expected_prior=0)
        n=m.refresh();status,f=n.recover(k)
        self.assertEqual(status,'recovered')
        self.assertFalse(f.mask>>i&1)
        self.assertEqual(f.mask.bit_count(),3)

    def test_dense_single_fallback(self):
        f=Field(tuple((i,i,(.2,.3,.5)) for i in range(64)))
        k=('lab','north',7,'sense','agent','who','patient')
        slot=Slot(k,f.mask,'0'*64)
        blocks=_build([(slot,f)],256,9413,192)
        self.assertEqual(len(blocks),1)
        np.testing.assert_allclose(values(blocks[0].unbind(9413)[k]),values(f),atol=1e-8)

if __name__=='__main__':unittest.main()
