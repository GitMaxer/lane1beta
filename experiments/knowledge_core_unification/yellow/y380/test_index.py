import unittest
from dataclasses import replace
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y374.resolver import Resolver as Scalar
from .index import Resolver
class Tests(unittest.TestCase):
    def test_exact_index_and_corruption(self):
        w=world(38091,2);m=HKB.acquire(w.body,('sense',),width=256,seed=11);a,b=[(*HOME,'sense','agent',s,'patient') for s in w.states]
        tr={a:[[100,10,11,101],[200,10,11,201]],b:[[100,12,13,101],[200,12,13,201]]}
        s=Scalar(m,tr);r=Resolver(m,tr);self.assertEqual(s._signatures,r._signatures)
        rq=[([200,10,11,101],None),([200,10,11,101],a),([200,10,11,999,101],None),([100,10,11,101,200,12,13,201],None)]
        self.assertEqual(r.route_many(rq),tuple(s.route(t,exclude=e) for t,e in rq))
        k=next(iter(r._index));old=r._index[k];r._index[k]=()
        with self.assertRaises(ValueError):r.route_many(rq)
        r._index[k]=old
        # A rehashed posting substitution used to issue the other source's
        # current proof because its boundary has the same length and tokens.
        r._index[(10,11)]=r._index[(12,13)];r._index_seal=r._index_digest()
        with self.assertRaises(ValueError):r.route(rq[0][0])
        r._index[(10,11)]=old;r._index_seal=r._index_digest()
        r._index[(12,13)]=();r._index_seal=r._index_digest()
        with self.assertRaises(ValueError):r.route_many(rq)
        r._index[(12,13)]=(1,);r._index_seal=r._index_digest()
        sig=r._signatures;r._signatures=(replace(sig[0],key=sig[1].key,proof=sig[1].proof,pins=sig[1].pins),sig[1]);r._seal=r._pin();r._rebuild()
        with self.assertRaises(ValueError):r.route(rq[0][0])
        r._signatures=sig;r._seal=r._pin();r._rebuild()
        w.body.revoke(w.receipts[a[5]][0])
        with self.assertRaises(ValueError):r.route_many(rq)
        m=m.refresh();self.assertEqual(r.refresh(m),1);self.assertIsNone(r.route(rq[0][0]))
if __name__=='__main__':unittest.main()
