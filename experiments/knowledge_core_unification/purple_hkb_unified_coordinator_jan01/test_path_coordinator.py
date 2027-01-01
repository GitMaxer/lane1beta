import unittest,json
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import request
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import slot
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.fixture import revision
from experiments.knowledge_core_unification.hkb.superposition import _probe
from source31 import build,panel,writes,revoke,bridge_key,BRIDGE
from deep30strict import PathCue
from bench29 import reachable_numeric
from fixture import combined
from path_coordinator import PathCoordinator
class Test(unittest.TestCase):
    def make(self):
        w,fw,c,l=combined(286301,True,factor_world=build(80301,'raw'))
        active=c.domains.active();samples=[next(s for s in w.held if slot(s.cell)==i)for i in active]
        qs=tuple((request(s),8)for s in samples)
        cues={k:PathCue(v)for k,v in panel(fw).items()}
        read=(_probe(bridge_key(fw['tag'],fw['xs'][fw['s1']],BRIDGE[0],fw['axes'][0][0])).wire(),)
        return w,fw,PathCoordinator(c),samples,qs,cues,read
    def test_one_CAS_multi_lane_source_context_bridge(self):
        w,fw,c,ss,qs,cues,read=self.make();f=(cues['switch01'].cues[0],);ps=(cues['switch01'],cues['alias_wrong_object'])
        c0,c1,_=fw['axes'][0];ops=prefix_ops(ss,'held-prefix')+writes(fw,'alias',c0,BRIDGE[1],c1,fw['ys'][fw['s1']],fw['bf']['alias'])
        handles=c.core.domains.state.handles;old=c.exchange(read,f,qs,ps);z=c.write(ops)
        self.assertEqual(z['actual_receipt_mutations'],len(ops));self.assertFalse(z['path']['source_replayed'])
        frame=c.exchange(read,f,qs,ps);x=json.loads(frame);self.assertTrue(c.verify(frame,read,f,qs,ps));self.assertFalse(c.verify(old,read,f,qs,ps))
        self.assertEqual([p['result']['status']for p in x['path_resonances']],['candidate_only','candidate_only'])
        self.assertTrue(all(y['status']=='hypothesis'for y in x['domain_hypotheses']['results']))
        self.assertEqual(c.core.domains.state.handles,handles);self.assertEqual(reachable_numeric(c),dict(raw=0,compact=1))
        z=c.write(revoke(fw,'alias'));y=json.loads(c.exchange(read,f,qs,ps));self.assertNotEqual(y['path_resonances'][1]['result']['status'],'candidate_only')
        self.assertEqual(y['domain_hypotheses']['results'],x['domain_hypotheses']['results'])
    def test_law_invalidation_no_unrelated_bridge_change(self):
        w,fw,c,ss,qs,cues,read=self.make();c.write(prefix_ops(ss,'held-prefix'));f=(cues['switch01'].cues[0],);ps=(cues['switch01'],)
        a=json.loads(c.exchange(read,f,qs,ps));i=c.core.domains.active()[0];s=next(x for x in w.fit if slot(x.cell)==i)
        z=c.write(tuple(revision(s,1,0,.2,restore=True)));self.assertEqual(z['domain']['invalidated_domains'],(i,))
        b=json.loads(c.exchange(read,f,qs,ps));self.assertEqual(a['path_resonances'][0]['result'],b['path_resonances'][0]['result'])
        def bridge_sem(x):
            return [(k,v['record'],v['read']['factual'] if v['read'] else None,v['read']['geometry']['proof'] if v['read'] else None)for k,v in x['path_resonances'][0]['bridge_evidence']]
        self.assertEqual(bridge_sem(a),bridge_sem(b))
        self.assertEqual(c.core.domains.confirm()['admitted'],(i,))
    def test_pending_refuses_then_resume_without_source_replay(self):
        w,fw,c,ss,qs,cues,read=self.make();c.write(prefix_ops(ss,'held-prefix'));c.core.body.combined_budget=c.core.body.allocation()['combined']
        c0,c1,_=fw['axes'][0];ops=writes(fw,'alias',c0,BRIDGE[1],c1,fw['ys'][fw['s1']],fw['bf']['alias']);z=c.write(ops)
        self.assertEqual(z['source_change'],'source_committed_memory_pending');f=(cues['switch01'].cues[0],);ps=(cues['alias_wrong_object'],)
        b=json.loads(c.exchange(read,f,qs,ps));self.assertEqual(b['path_resonances'][0]['status'],'pending_memory')
        n=len(c.core.body.owner._journal);c.resume(budget=100000000);b=json.loads(c.exchange(read,f,qs,ps));self.assertEqual(b['path_resonances'][0]['result']['status'],'candidate_only')
        self.assertEqual(len(c.core.body.owner._journal),n)
if __name__=='__main__':unittest.main()
