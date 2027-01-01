import unittest,json
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import request
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.fixture import revision
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops,actual_target_ops
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import slot
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
from experiments.knowledge_core_unification.hkb.body import _receipt
from fixture27 import new_target,target_key
from search27 import panel
from public29 import FactorCue
from bench29 import reachable_numeric
from fixture import combined
class Tests(unittest.TestCase):
    def make(self):
        lw,fw,c,l=combined(285901,True);ss=[next(s for s in lw.held if slot(s.cell)==i)for i in c.domains.active()];qs=tuple((request(s),8)for s in ss)
        cues={x['kind']:FactorCue.from_panel(x,fw['width'])for x in panel(fw)}
        reads=(_probe(target_key(fw['tag'],*fw['chosen'])).wire(),)
        return lw,fw,c,l,ss,qs,cues,reads
    def test_one_CAS_updates_independent_factor_and_law_views(self):
        lw,fw,c,l,ss,qs,cues,reads=self.make();f=(cues['old'],cues['missing_combo']);old=c.exchange(reads,f,qs);state=c.current_source();handles=c.domains.state.handles
        ops=prefix_ops(ss,'held-prefix')+new_target(fw,fw['future']['combo']);z=c.write(ops)
        self.assertEqual(z['actual_receipt_mutations'],len(ops));self.assertFalse(z['source_replayed']);self.assertEqual(c.current_source()[0],state[0]+len(ops));self.assertEqual(c.domains.state.handles,handles);self.assertTrue(l.current())
        frame=c.exchange(reads,f,qs);x=json.loads(frame);self.assertTrue(c.verify(frame,reads,f,qs));self.assertFalse(c.verify(old,reads,f,qs))
        self.assertTrue(all(y['status']=='hypothesis'for y in x['domain_hypotheses']['results']));self.assertEqual(x['factor_resonances'][1]['status'],'candidate_only');self.assertEqual(reachable_numeric(c),dict(raw=0,compact=1))
        self.assertEqual(set(c.factor.a.w),{'body','tag','width'})
    def test_pending_source_visible_factor_and_law_refuse_then_reissue(self):
        lw,fw,c,l,ss,qs,cues,reads=self.make();c.write(prefix_ops(ss,'held-prefix'));c.body.combined_budget=c.body.allocation()['combined']
        key=fw['future']['combo'];op=new_target(fw,key);f=(cues['missing_combo'],);read=(_probe(target_key(fw['tag'],*key)).wire(),)
        z=c.write(op);self.assertEqual(z['source_change'],'source_committed_memory_pending')
        frame=json.loads(c.exchange(read,f,qs));self.assertEqual(frame['factor_resonances'][0]['status'],'pending_memory');self.assertTrue(all(x['status']=='pending_memory'for x in frame['domain_hypotheses']['results']))
        self.assertEqual(frame['source_reads'][0]['body']['factual']['status'],'observed')
        zz=c.resume(budget=100000000);self.assertIsNotNone(c.current_source()[1]);self.assertEqual(zz['factor']['status'],'current')
        frame=json.loads(c.exchange(read,f,qs));self.assertEqual(frame['factor_resonances'][0]['status'],'candidate_only');self.assertTrue(all(x['status']=='hypothesis'for x in frame['domain_hypotheses']['results']))
    def test_external_missed_transition_retires_factor_not_source(self):
        lw,fw,c,l,ss,qs,cues,reads=self.make();c.body.write(new_target(fw,fw['future']['combo']));c.body.write(prefix_ops(ss,'held-prefix'))
        z=c.sync_factor();self.assertEqual(z['status'],'rebuild_required');self.assertFalse(z['source_replayed'])
        frame=json.loads(c.exchange(reads,(cues['old'],),qs));self.assertEqual(frame['factor_resonances'][0]['status'],'rebuild_required')
        c.rebuild_factor();frame=json.loads(c.exchange(reads,(cues['old'],),qs));self.assertEqual(frame['factor_resonances'][0]['status'],'candidate_only')
