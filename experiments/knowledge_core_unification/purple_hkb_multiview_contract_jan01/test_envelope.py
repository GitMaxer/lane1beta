import unittest,json
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops
from source31 import writes,BRIDGE
import test_path_coordinator
from envelope import issue,receive,normalized

class Tests(unittest.TestCase):
    def make(self):
        lw,fw,c,ss,qs,cues,read=test_path_coordinator.Test().make()
        c.write(prefix_ops(ss,'held-prefix'));f=(cues['switch01'].cues[0],);ps=(cues['switch01'],cues['alias_wrong_object'],cues['role_mix'])
        return fw,c,qs,read,f,ps
    def test_exact_source_factor_law_path_separate(self):
        fw,c,qs,read,f,ps=self.make();raw=issue(c,read,f,qs,ps);x=json.loads(raw)
        self.assertEqual(receive(raw,c,read,f,qs,ps)['status'],'verified_separate_evidence_only')
        lanes=x['lanes'];self.assertEqual(len(lanes['blue']),len(qs)+5)
        self.assertTrue(all(u['probability'] is None for u in lanes['uncertainty']))
        self.assertTrue(all(v['answer']is None and v['logit']is None and v['token_id']is None and v['physical_state']is None for v in lanes['yellow']))
        self.assertTrue(all(v['source_authority']is False and v['execution_permitted']is False for k in lanes for v in lanes[k]))
        self.assertEqual(lanes['blue'][0]['kind'],'observed_geometry')
        self.assertEqual(lanes['blue'][1]['kind'],'candidate_associated_geometry_proof')
        self.assertTrue(all(v['kind']=='hypothetical_geometry'and v['ordinal_from_actual_source']is False for v in lanes['blue'][2:2+len(qs)]))
        y=lanes['yellow'][-3:];u=lanes['uncertainty'][-3:]
        self.assertIsNotNone(y[0]['candidate_endpoint']);self.assertIsNone(y[1]['candidate_endpoint']);self.assertIsNone(y[2]['candidate_endpoint'])
        self.assertEqual(u[2]['distinct_path_count'],16)
        self.assertTrue(all(v['chart_time_is_occurrence_order']is False and v['context_scope']=='object_and_directed_context_generic_over_semantic_roles'for v in u))
    def test_forged_probability_rehashed_source_and_stale(self):
        fw,c,qs,read,f,ps=self.make();raw=issue(c,read,f,qs,ps);x=json.loads(raw);x['lanes']['uncertainty'][0]['probability']=.999
        self.assertNotEqual(receive(encode(x),c,read,f,qs,ps)['status'],'verified_separate_evidence_only')
        x=json.loads(raw);x['binding_owner']='foreign-same-state';self.assertEqual(receive(encode(x),c,read,f,qs,ps)['status'],'foreign_owner')
        x=json.loads(raw);x['body']['domain_hypotheses']['results'][0]['blue']['weights']=[1.,0.,0.]
        x['evidence_sha256']=sha256(encode(x['body'])).hexdigest();x['lanes']=normalized(x['body'])
        self.assertEqual(receive(encode(x),c,read,f,qs,ps)['status'],'not_current_exact_evidence')
        c0,c1,_=fw['axes'][0];ops=writes(fw,'alias',c0,BRIDGE[1],c1,fw['ys'][fw['s1']],fw['bf']['alias']);c.write(ops)
        self.assertEqual(receive(raw,c,read,f,qs,ps)['status'],'stale_or_wrong_cut')
    def test_pending_fact_no_optional_authority(self):
        fw,c,qs,read,f,ps=self.make();c.core.body.combined_budget=c.core.body.allocation()['combined']
        c0,c1,_=fw['axes'][0];ops=writes(fw,'alias',c0,BRIDGE[1],c1,fw['ys'][fw['s1']],fw['bf']['alias']);change=c.write(ops)
        self.assertEqual(change['source_change'],'source_committed_memory_pending')
        raw=issue(c,read,f,qs,ps);x=json.loads(raw);self.assertEqual(receive(raw,c,read,f,qs,ps)['status'],'verified_separate_evidence_only')
        self.assertEqual(x['lanes']['uncertainty'][0]['source_status'],'observed');self.assertEqual(x['lanes']['blue'][0]['kind'],'unavailable_geometry')
        self.assertTrue(all(v['status']=='pending_memory'for v in x['lanes']['yellow'][1:]))
        self.assertTrue(all(v['probability']is None for v in x['lanes']['uncertainty']))
if __name__=='__main__':unittest.main()
