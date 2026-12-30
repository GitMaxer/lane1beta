import unittest
from collections import defaultdict
import numpy as np
import torch
import quad_panel as qp
import quad_leaf as ql
import relation_writer as rw
class QuadTests(unittest.TestCase):
    def test_inventory_and_no_answer(self):
        events=qp.queries();facts=qp.facts();truth=qp.teacher(events,facts)
        self.assertEqual(len(facts),40)
        self.assertEqual(len(events),65)
        by=defaultdict(set)
        for q in events:
            if q.split=="held_wrapper":
                y=truth[q.source_id];self.assertNotIn(y.encode(),q.raw);by[q.key].add(y)
            elif q.split=="negative":self.assertIsNone(truth[q.source_id])
        self.assertEqual(len(by),5);self.assertEqual({len(v)for v in by.values()},{4})
    def test_sequential_disjoint_equal_schedule(self):
        e=qp.queries()
        for w in range(1,7):
            r=qp.schedule(e,w);self.assertEqual(len({q.source_id for q in r}),20)
            self.assertEqual({q.context.literal for q in r},set(qp.CONTEXTS[((w-1)//3)*2:((w-1)//3)*2+2]))
        self.assertFalse(set(q.source_id for q in qp.schedule(e,3))&set(q.source_id for q in qp.schedule(e,4)))
    def test_geometry_controls(self):
        rng=np.random.default_rng(42)
        for _ in range(50):
            x=torch.from_numpy(rng.normal(size=64).astype(np.float32));x=torch.nn.functional.normalize(x,dim=0)
            z=torch.stack([ql.geometry(x,c,"q4",False)[0]for c in qp.CONTEXTS]).double()
            self.assertLess(float((z@z.T-torch.eye(4,dtype=torch.float64)*x.double().square().sum()).abs().max()),2e-15)
            for i,c in enumerate(qp.CONTEXTS):
                self.assertTrue(torch.equal(ql.geometry(x,c,"axis_reuse",True)[0],z[i%2].float()))
            with self.assertRaises(RuntimeError):ql.geometry(x,"central archive","q4",False)
    def test_source_receipts(self):
        ev=qp.queries();qr,fr,rec=rw.registries(ev,qp.facts())
        try:
            q=next(e for e in ev if e.source_id=="neg-fifth")
            self.assertIsNone(ql.derive(q,*rec[q.source_id]))
            for e in ev:
                if e.split=="held_wrapper":
                    a,b=rec[e.source_id];l=ql.derive(e,a,b);self.assertEqual(l[0].identity,a.identity);self.assertNotEqual(l[0].key,a.key)
                    status,p=fr.qualify(qr,a,b,"partner");self.assertEqual(status,"QUALIFIED");self.assertTrue(fr.current(p,qr,a,b,"partner"));fr.release(p)
            first=next(e for e in ev if e.source_id=="held-0-0-giver");a,b=rec[first.source_id]
            status,p=fr.qualify(qr,a,b,"partner");self.assertEqual(status,"QUALIFIED");qr.revoke(b.occurrence_id);self.assertFalse(fr.current(p,qr,a,b,"partner"));fr.release(p)
        finally:fr.close()
if __name__=="__main__":unittest.main()
