import unittest,json
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import request
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import slot
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops
from source34 import build,panel,bridge_write,revoke,scope_key,RBRIDGE,SCOPE_IN
from fixture import combined
from role_coordinator import RolePathCoordinator
from envelope import issue,receive
class Tests(unittest.TestCase):
    def make(self):
        w,fw,core,l=combined(287201,True,factor_world=build(80601));c=RolePathCoordinator(core);ss=[next(s for s in w.held if slot(s.cell)==i)for i in core.domains.active()]
        qs=tuple((request(s),8)for s in ss);p=panel(fw);paths=(p['A'],p['B'],p['ambiguous_roles']);f=(paths[0].cues[0],);read=(_probe(scope_key(fw['tag'],RBRIDGE[0],SCOPE_IN)).wire(),)
        return fw,c,ss,read,f,qs,paths
    def test_explicit_role_scope_not_generic_bridge(self):
        fw,c,ss,read,f,qs,paths=self.make();a=issue(c,read,f,qs,paths);x=json.loads(a)
        self.assertEqual(receive(a,c,read,f,qs,paths)['status'],'verified_separate_evidence_only')
        self.assertEqual([r['result']['status']for r in x['body']['role_path_resonances'][:2]],['candidate_only','unresolved_refusal'])
        self.assertTrue(all(v['context_scope']=='object_direction_incoming_outgoing_semantic_pair'and v['chart_time_is_occurrence_order']is False for v in x['lanes']['uncertainty'][-3:]))
        self.assertNotIn('path_resonances',x['body'])
        z=c.write(prefix_ops(ss,'held-prefix')+bridge_write(fw,RBRIDGE[1],'actual-bridge-B'));self.assertFalse(z['role_path']['source_replayed'])
        b=issue(c,read,f,qs,paths);y=json.loads(b);self.assertEqual(receive(a,c,read,f,qs,paths)['status'],'stale_or_wrong_cut')
        self.assertEqual([r['result']['status']for r in y['body']['role_path_resonances']],['candidate_only','candidate_only','ambiguous_paths'])
        self.assertEqual(y['body']['role_path_resonances'][2]['result']['count'],2)
        self.assertTrue(all(r['status']=='hypothesis'for r in y['body']['domain_hypotheses']['results']))
        c.write(revoke(fw,'actual-bridge-A'));q=json.loads(issue(c,read,f,qs,paths))
        self.assertEqual([r['result']['status']for r in q['body']['role_path_resonances'][:2]],['unresolved_refusal','candidate_only'])
        self.assertEqual(y['body']['domain_hypotheses']['results'],q['body']['domain_hypotheses']['results'])
    def test_role_pending_explicit_refusal(self):
        fw,c,ss,read,f,qs,paths=self.make();c.write(prefix_ops(ss,'held-prefix'));c.core.body.combined_budget=c.core.body.allocation()['combined']
        z=c.write(bridge_write(fw,RBRIDGE[1],'actual-bridge-B'));self.assertEqual(z['source_change'],'source_committed_memory_pending')
        raw=issue(c,read,f,qs,paths);x=json.loads(raw);self.assertEqual(receive(raw,c,read,f,qs,paths)['status'],'verified_separate_evidence_only')
        self.assertTrue(all(y['status']=='source_not_current'for y in x['body']['role_path_resonances']))
        self.assertEqual(x['body']['source_reads'][0]['body']['factual']['status'],'observed')
        self.assertTrue(all(y['probability'] is None for y in x['lanes']['uncertainty']))
if __name__=='__main__':unittest.main()
