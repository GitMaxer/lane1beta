import unittest
from collections import defaultdict
import numpy as np
import torch
import oct_panel as op
import oct_leaf as ol
import quad_leaf as old
import relation_writer as rw
import audit as qa
class OctContract(unittest.TestCase):
    def test_inventory_and_no_answer(self):
        e=op.queries();f=op.facts();t=op.teacher(e,f);self.assertEqual(len(f),144);self.assertEqual(len(e),149)
        by=defaultdict(set)
        for q in e:
            if q.split=="held_wrapper":
                y=t[q.source_id];self.assertNotIn(y.encode(),q.raw);by[q.key].add(y)
            elif q.split=="negative":self.assertIsNone(t[q.source_id])
        self.assertEqual(len(by),9);self.assertEqual({len(v)for v in by.values()},{8})
    def test_schedule_disjoint(self):
        e=op.queries();ph=[]
        for p in range(4):
            one=[]
            for w in range(1+3*p,4+3*p):
                a=op.schedule(e,w);self.assertEqual(len({q.source_id for q in a}),18)
                self.assertEqual({q.context.literal for q in a},set(op.CONTEXTS[2*p:2*p+2]))
                one.append({q.source_id for q in a})
            self.assertEqual(one[0],one[1]);self.assertEqual(one[1],one[2]);ph.append(one[0])
        self.assertEqual(len(set.union(*ph)),72)
    def test_geometry_controls_and_independent_octonion(self):
        rng=np.random.default_rng(42)
        for _ in range(20):
            x=torch.from_numpy(rng.normal(size=64).astype(np.float32));x=torch.nn.functional.normalize(x,dim=0)
            a=torch.stack([ol.geometry(x,c,"q8",False)[0]for c in op.CONTEXTS]).double()
            self.assertLess(float((a@a.T-torch.eye(8,dtype=torch.float64)*x.double().square().sum()).abs().max()),2e-15)
            for i,c in enumerate(op.CONTEXTS):
                self.assertEqual(a[i].float().numpy().tobytes(),qa.action(x.numpy(),i).tobytes())
                self.assertTrue(torch.equal(ol.geometry(x,c,"reuse4",True)[0],a[i%4].float()))
                self.assertTrue(torch.equal(ol.geometry(x,c,"leaf_only",False)[0],x))
        with self.assertRaises(RuntimeError):ol.geometry(x,"garden archive","q8",False)
    def test_versioned_source_authority(self):
        events=op.queries();qr,fr,rec=rw.registries(events,op.facts())
        try:
            q=next(e for e in events if e.source_id=="neg-ninth");self.assertIsNone(ol.derive(q,*rec[q.source_id]))
            for e in events:
                if e.split=="held_wrapper":
                    a,b=rec[e.source_id];l=ol.derive(e,a,b);self.assertEqual(l[0].identity,a.identity);self.assertNotEqual(l[0].key,a.key)
                    self.assertIn("geometry:octonion-v1",l[0].scope)
                    if e.context.literal in op.CONTEXTS[:4]:self.assertNotEqual(old.derive(e,a,b)[0].key,l[0].key)
                    status,p=fr.qualify(qr,a,b,"partner");self.assertEqual(status,"QUALIFIED");self.assertTrue(fr.current(p,qr,a,b,"partner"));fr.release(p)
            t=next(e for e in events if e.source_id=="held-0-0-giver");a,b=rec[t.source_id];status,p=fr.qualify(qr,a,b,"partner");qr.revoke(b.occurrence_id);self.assertFalse(fr.current(p,qr,a,b,"partner"));fr.release(p)
        finally:fr.close()
    def test_panel_inventory_and_retention(self):
        held=qa.keys(0,8);neg=["neg-ninth","neg-person","neg-ambiguous","neg-negated","neg-missing"]
        expected=qa.panel_inventory(held,neg);self.assertEqual(len(expected),267)
        p={k:dict(exact=k[0].startswith("phase-"),ranks=[dict(eventful=True)])for k in expected}
        m=qa.terminal_metrics(p)
        self.assertEqual(m["final_exact"],72);self.assertEqual(m["eight_context_sets"],9);self.assertEqual(m["original_acquired_retained"],72)
        self.assertEqual([x["prior_exact"]for x in m["phases"]],[0,18,36,54])
if __name__=="__main__":unittest.main()
