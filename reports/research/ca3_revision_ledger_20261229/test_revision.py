import json,lzma,unittest,copy
from dataclasses import replace
from pathlib import Path
import torch
from revision import Event,UnsafeRevision,sha,state,equal,replay,seal,stage_revision,verify_ledger
def read(n):
    p=Path(__file__).with_name(n+'.json')
    return json.loads(p.read_bytes() if p.exists() else lzma.decompress(p.with_suffix('.json.xz').read_bytes()))
def event(i,vec,answer):
    return Event(str(i),0,(10,),(10,),vec,(10,),(answer,50256),(answer,),1.5)
class RevisionContract(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.e0=event(0,torch.eye(64)[0],100)
        self.e1=event(1,torch.eye(64)[0],200)
        self.e2=event(2,torch.eye(64)[2],300)
        self.events=[self.e0,self.e1,self.e2]
        self.ro,self.assign=replay(self.events,[('0','2')],71)
        self.links=[('0','2')];self.seal=seal(self.events,self.assign,self.links,self.ro)
    def test_noninvertible_and_forged_binding_limit(self):
        a,b=self.e0,self.e1
        swapped=[replace(b,eid='0'),replace(a,eid='1'),self.e2]
        other,assign=replay(swapped,self.links,71)
        self.assertTrue(equal(self.ro,other))
        # A digest newly minted over fabricated history is not independent
        # provenance. It can validate if the state is non-injective.
        verify_ledger(self.ro,swapped,self.assign,self.links,seal(swapped,self.assign,self.links,self.ro))
        with self.assertRaises(UnsafeRevision):verify_ledger(self.ro,swapped,self.assign,self.links,self.seal)
    def test_group_closure_and_exactness(self):
        revised=[self.e0,replace(self.e1,q=torch.eye(64)[1],cue_ids=(11,)),self.e2]
        r,own,meta=stage_revision(self.ro,self.events,self.assign,self.links,self.seal,revised,71)
        oracle,assign=replay(revised,self.links,71)
        self.assertTrue(equal(r,oracle));self.assertEqual(own,assign)
        self.assertEqual(meta['affected_events'],2);self.assertEqual(meta['retained_rows'],1)
        self.assertEqual(r.episode_trace(own['0']),[100,50256])
        self.assertEqual(r.episode_trace(own['1']),[200,50256])
    def test_capacity_boundary_refusal(self):
        with self.assertRaisesRegex(UnsafeRevision,'capacity'):verify_ledger(self.ro,[self.e0]*4096,self.assign,self.links,self.seal)
    def test_invalid_new_cue_and_response(self):
        before=state(self.ro)
        for bad in (replace(self.e1,q=torch.full((64,),float('nan'))),replace(self.e1,q=torch.zeros(64)),replace(self.e1,response=(777,50256)),replace(self.e1,content=(True,))):
            with self.subTest(bad=bad.eid),self.assertRaises(UnsafeRevision):
                stage_revision(self.ro,self.events,self.assign,self.links,self.seal,[self.e0,bad,self.e2],71)
            self.assertEqual(state(self.ro),before)
    def test_reverse_interaction_budget(self):
        rev=[self.e0,replace(self.e1,q=self.e2.q,cue_ids=(11,)),self.e2]
        with self.assertRaisesRegex(UnsafeRevision,'collision'):stage_revision(self.ro,self.events,self.assign,self.links,self.seal,rev,71)
        with self.assertRaisesRegex(UnsafeRevision,'budget'):stage_revision(self.ro,self.events,self.assign,self.links,self.seal,rev,71,expand=True,max_affected=2)
        r,own,meta=stage_revision(self.ro,self.events,self.assign,self.links,self.seal,rev,71,expand=True)
        oracle,a=replay(rev,self.links,71)
        self.assertTrue(equal(r,oracle));self.assertEqual(own,a);self.assertEqual(len(meta['rounds']),2)
        self.assertEqual(r.episode_trace_status(own['1']),'ambiguous')
class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first=read('receipt_v3');cls.second=read('adaptive_receipt_v2')
    def test_native_noninvertibility(self):
        a=self.first['noninvertibility'];self.assertEqual(len(a),2)
        self.assertTrue(all(x['final_equal'] and x['assignment_equal'] and x['retained_first_history']!=x['retained_second_history'] for x in a))
    def test_native_revisions(self):
        a=self.first['results'];self.assertEqual(len(a),12)
        for x in a:
            self.assertTrue(all(x[f] for f in ('byte_exact','assignment_exact','unaffected_row_exact','links_exact','source_unchanged')))
            self.assertEqual((x['old_ambiguous'],x['new_ambiguous']),(8,0))
            self.assertEqual(x['meta']['changed'],8);self.assertEqual(x['meta']['affected_events'],16)
            self.assertTrue(all(y['equal'] and y['correct'] for y in x['cleanup']))
            self.assertEqual(x['naive_usage_changed_bins'],66);self.assertFalse(x['naive_exact'])
            self.assertTrue(all(y['naive_score']!=y['oracle']['score'] and y['naive_selected']==y['oracle']['index'] for y in x['cleanup']))
            self.assertTrue(all(v!='unexpected_acceptance' for v in x['negative'].values()))
    def test_cross_dependencies(self):
        a=self.second['results'];self.assertEqual(len(a),12)
        for x in a:
            self.assertTrue(all(x[f] for f in ('byte_exact','ownership_exact','links_exact','old_unchanged','shared_corrected')))
            self.assertEqual(x['meta']['retained_rows'],3)
            self.assertEqual(x['meta']['replay_writes'],6)
            self.assertEqual(x['corrected_trace_status'],'ambiguous' if x['contradiction'] else 'unique')
            self.assertEqual(x['first_refusal'],'cross-partition candidate collision')
            self.assertEqual(x['budget_refusal'],'revision dependency budget exceeded')
    def test_stock_physical_preparation(self):
        a=self.second['physical'];self.assertEqual(self.second['physical_ticks'],96)
        self.assertTrue(all(x['route_exact'] for x in a))
        self.assertEqual(sum(r['correct'] for p in a for r in p['arms']['old']['rows']),0)
        self.assertEqual(sum(r['correct'] for p in a for r in p['arms']['staged']['rows']),6)
if __name__=='__main__':unittest.main()
