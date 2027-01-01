import unittest,json
from dataclasses import replace
from ..hkb.body import _receipt
from ..purple_hkb_deep_law_jan01.histories import request
from ..purple_hkb_deep_law_jan01.law import HistoryIndex
from ..purple_hkb_packed_domains_jan01.domains import slot,stamps
from ..purple_hkb_packed_domains_jan01.read import predict as baseline
from ..purple_hkb_law_exchange_jan01.exchange import _IssuedM
from ..purple_hkb_public_interface_jan01.interface import Revoke
from .fixture import build,prefix_ops,actual_target_ops
from .exchange import issue,verify

class Tests(unittest.TestCase):
    def make(self):
        w,d,l=build(284701,True);samples=[next(s for s in w.held if slot(s.cell)==i)for i in d.active()];return w,d,l,samples,tuple((request(s),8)for s in samples)
    def test_real_query_prefix_does_not_change_training_M_law(self):
        w,d,l,samples,qs=self.make();before=d.tape.roots_for(8);h=d.state.handles;old=issue(d,qs)
        r=d.transact(prefix_ops(samples,'held-prefix'));self.assertEqual(r['invalidated_domains'],());self.assertEqual(d.tape.roots_for(8),before);self.assertEqual(d.state.handles,h);self.assertTrue(l.current());self.assertFalse(verify(old,d,qs))
        z=json.loads(issue(d,qs));self.assertTrue(verify(issue(d,qs),d,qs));self.assertTrue(all(r['status']=='hypothesis' and r['blue']['ordinal']is None for r in z['results']))
        for s in samples:
            p=baseline(_IssuedM(d.actual.body),request(s),8,d,HistoryIndex.issue(d.actual.owner,capacity=4096));self.assertEqual(p.status,'source_group_overlap')
    def test_actual_target_acquire_revoke_and_no_stale_law(self):
        w,d,l,samples,qs=self.make();d.transact(prefix_ops(samples,'held-prefix'));s=samples[0];i=slot(s.cell);h=d.state.handles[i];old=issue(d,qs)
        r=d.transact(actual_target_ops(s,'held-truth'));self.assertIn(i,r['invalidated_domains']);self.assertFalse(h.current());self.assertFalse(verify(old,d,qs))
        z=json.loads(issue(d,qs));self.assertEqual(z['results'][0]['status'],'observed_fact');self.assertIsNotNone(z['results'][0]['blue']['ordinal']);self.assertIsNone(z['results'][0]['domain_model'])
        rv=tuple(Revoke(_receipt(p))for p,row in d.actual.owner._active.values() if row.event==s.tag+'-event-2')
        d.transact(rv);d.confirm();self.assertFalse(h.current());self.assertEqual(json.loads(issue(d,qs))['results'][0]['status'],'revoked_disputed_or_unknown_exception')
    def test_train_group_overlap_refused_without_destroying_other_domain(self):
        w,d,l,samples,qs=self.make();d.transact(prefix_ops(samples,'held-prefix'));s=replace(next(x for x in w.held if slot(x.cell)==d.active()[0] and x not in samples),partition='fit')
        d.transact(prefix_ops([s],'fit'));z=json.loads(issue(d,((request(s),8),)))['results'][0];self.assertEqual(z['status'],'actual_training_scope_overlap');self.assertTrue(all(x['status']=='hypothesis'for x in json.loads(issue(d,qs))['results']))
