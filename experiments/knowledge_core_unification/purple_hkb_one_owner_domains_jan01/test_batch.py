import unittest,json
from dataclasses import replace,asdict
from ..purple_hkb_deep_law_jan01.histories import request,SCHEMA
from ..purple_hkb_deep_law_jan01.law import HistoryIndex
from ..purple_hkb_packed_domains_jan01.domains import slot
from ..purple_hkb_packed_domains_jan01.read import predict
from ..purple_hkb_law_exchange_jan01.exchange import _IssuedM
from ..purple_compact_sole_jan01.gate import CompactGate,CodecPolicy
from ..purple_hkb_public_interface_jan01.interface import Write
from ..purple_hkb_law_exchange_jan01.test_exchange import packet
from .test_gate import fixture,aba_ops
from .batch import issue,verify

def query(w,i,j):
    samples=[next(s for s in w.held if slot(s.cell)==k)for k in (i,j)]
    w.install(w.prefix,samples,(0,1),'held-prefix')
    b=CompactGate(w.prefix,CodecPolicy(tuple(sorted(SCHEMA)),w.seed,representation='flat',locality='direct'),100000000)
    return samples,b,tuple((request(s),8)for s in samples)
class Tests(unittest.TestCase):
    def test_exact_batch_and_typed_blue_yellow(self):
        w,o,d,i,j,e,s=fixture();ss,b,q=query(w,i,j);raw=issue(b,q,d);x=json.loads(raw)
        self.assertTrue(verify(raw,b,q,d));self.assertFalse(x['source_authority']);self.assertFalse(x['execution_permitted'])
        for (r,f),z in zip(q,x['results'],strict=True):
            expect=asdict(predict(_IssuedM(b),r,f,d,HistoryIndex.issue(b.owner)));self.assertEqual(z['result'],json.loads(json.dumps(expect)))
            self.assertEqual(z['status'],'hypothesis');self.assertIsNone(z['blue']['ordinal']);self.assertIsNone(z['blue']['confidence']);self.assertIsNone(z['yellow']['token_id']);self.assertEqual(len(z['yellow']['observed_prefix_proofs']),2)
        self.assertFalse(verify(raw,b,q[::-1],d));self.assertFalse(verify(raw+b' ',b,q,d))
    def test_ABA_domain_old_wire_stale_other_current(self):
        w,o,d,i,j,e,s=fixture();ss,b,q=query(w,i,j);old=issue(b,q,d);h=d.state.handles[j];d.transact(aba_ops(o.owner,s))
        new=json.loads(issue(b,q,d));self.assertFalse(verify(old,b,q,d));self.assertEqual([x['status']for x in new['results']],['domain_unqualified','hypothesis']);self.assertTrue(h.current())
        d.confirm();new=json.loads(issue(b,q,d));self.assertEqual([x['status']for x in new['results']],['hypothesis','hypothesis']);self.assertFalse(verify(old,b,q,d))
    def test_observed_fact_precedence_without_model(self):
        w,o,d,i,j,e,s=fixture();ss,b,q=query(w,i,j);a=ss[0];b.write((Write(packet(a,'red',0,a.states[3]),None),Write(packet(a,'blue',0,a.states[3]),None)))
        z=json.loads(issue(b,q,None))['results'][0];self.assertEqual(z['status'],'observed_fact');self.assertIsNone(z['domain_model']);self.assertIsNotNone(z['blue']['ordinal']);self.assertFalse(z['blue']['source_authority'])
    def test_exact_copied_state_refused_and_cannot_revive(self):
        w,o,d,i,j,e,s=fixture();ss,b,q=query(w,i,j);raw=issue(b,q,d);old=d.state;h=d.state.handles[j]
        d.state=replace(old);self.assertFalse(d.current());self.assertFalse(h.current());self.assertFalse(verify(raw,b,q,d))
        d.state=old;self.assertFalse(d.current());self.assertFalse(h.current())
