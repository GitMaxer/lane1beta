"""Actual immutable archive fixture controls; no native execution."""
import copy,dataclasses,json,os,sys,unittest
from pathlib import Path
import numpy as np
from bridge import *
class Bridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths=[Path(os.environ['P61']),Path(os.environ['P72'])]
        sys.path.insert(0,str(paths[0].resolve()));import relative_path
        cls.r=relative_path
        cls.c=json.loads(Path(os.environ.get('P86_CATALOG','catalog.json')).read_text())
        cls.p=[load(path,seed)for path,seed in zip(paths,(3669,6101))]
        cls.e=[verify_catalog(c,p,seed)for c,p,seed in zip(cls.c,cls.p,(3669,6101))]
        cls.q=next(q for q in cls.p[0]['panels']if q['arm']=='AAB'and q['group']==0)
        cls.t=boundary(cls.c[0],cls.q)
    def test_exact_native_receipt_and_distinct_preparation(self):
        for c,p,e in zip(self.c,self.p,self.e):
            panels=[bind(c,q,boundary(c,q),e,self.r)for q in p['panels']]
            self.assertEqual(len(panels),84)
            self.assertEqual(sum(q['source_presentations']-q['distinct_existing_occurrences']for q in panels),36)
            self.assertEqual(sum(q['new_lexical_occurrences']+q['new_writer_grants']for q in panels),0)
            self.assertTrue(all(not q['live_authority']and q['registry_epoch'] is None for q in panels))
    def test_same_content_independent_observation_owner_vs_duplicate(self):
        for k,a in self.e[0].items():
            b=self.e[1][k];self.assertEqual(a['raw_sha'],b['raw_sha']);self.assertEqual(a['actual_ids'],b['actual_ids'])
            self.assertEqual(a['parent_byte_start'],b['parent_byte_start'])
            self.assertNotEqual(occurrence(self.c[0],a),occurrence(self.c[1],b))
            self.assertEqual(deduplicate_evidence(self.c[0],[a,a]),1)
            bad=copy.deepcopy(a);bad['actual_ids'][0]+=1
            with self.assertRaises(ValueError):deduplicate_evidence(self.c[0],[a,bad])
    def test_counterfactual_foreign_owner_stale_crossed_boundary(self):
        other=next(q for q in self.p[1]['panels']if q['arm']=='AAB'and q['group']==0)
        crossed=next(q for q in self.p[0]['panels']if q['arm']=='ABA'and q['group']==0)
        for t in (boundary(self.c[1],other),boundary(self.c[0],crossed),dataclasses.replace(self.t,clock=self.t.clock+1),dataclasses.replace(self.t,ledger='0'*64),dataclasses.replace(self.t,W='0'*64)):
            with self.assertRaises(ValueError):bind(self.c[0],self.q,t,self.e[0],self.r)
    def test_missing_motor_and_duplicate_physical_frame(self):
        # The outer pinned panel rejects both changes. Test structural checks as
        # well by passing a newly matched synthetic boundary: never a live grant.
        for change in ('missing_motor','duplicate_tick','no_event','source_as_zero'):
            p=copy.deepcopy(self.q)
            if change=='missing_motor':p['frames'].pop();p['events'].pop()
            elif change=='duplicate_tick':p['frames'][1]['tick']=p['frames'][0]['tick']
            elif change=='no_event':p['events'].pop()
            else:p['frames'][0].update(kind='zero_control',identity=None,role=None)
            with self.assertRaises((ValueError,RuntimeError)):bind(self.c[0],p,self.t,self.e[0],self.r)
            with self.assertRaises((ValueError,RuntimeError)):bind(self.c[0],p,boundary(self.c[0],p),self.e[0],self.r)
    def test_zero_real_frame_not_source(self):
        q=next(p for p in self.p[0]['panels']if p['arm']=='0AB' and p['group']==0);a=bind(self.c[0],q,boundary(self.c[0],q),self.e[0],self.r)
        zero=next(f for f in a['frames']if f['kind']=='zero_control');self.assertIsNone(zero['source_occurrence']);self.assertFalse(zero['router_nonzero'])
        # Coherently rehash descriptor and typed physical frame with a nonzero
        # actual copied source pole; refusal is structural, not just outer pin.
        bad=copy.deepcopy(q);src=next(x for x in bad['events']if np.count_nonzero(vector(x['input'])))
        bad['events'][0]['input']=src['input'];bad['frames'][0]['input_sha']=src['input']['sha256']
        bad['path']=self.r.descriptors(tuple(self.r.Frame(**x)for x in bad['frames']),0,source_sha=bad['source_sha'],authority=True)
        with self.assertRaisesRegex(ValueError,'zero input'):bind(self.c[0],bad,boundary(self.c[0],bad),self.e[0],self.r)
    def test_archived_occurrence_may_not_be_rebound(self):
        e=copy.deepcopy(self.e[0]);k=self.q['frames'][0]['identity'];e.pop(k)
        with self.assertRaisesRegex(ValueError,'missing historical occurrence'):bind(self.c[0],self.q,self.t,e,self.r)
        e=copy.deepcopy(self.e[0]);e[k]['group']=2
        with self.assertRaisesRegex(ValueError,'crossed source-group'):bind(self.c[0],self.q,self.t,e,self.r)
        e=copy.deepcopy(self.e[0]);e[k]['pole_sha']='0'*64
        with self.assertRaisesRegex(ValueError,'matches admitted'):bind(self.c[0],self.q,self.t,e,self.r)
    def test_no_fabricated_registry_epoch_live_grant(self):
        with self.assertRaises(ValueError):dataclasses.replace(self.t,registry_epoch=12)
        with self.assertRaises(ValueError):live_grant(self.q,self.t,self.e[0])
        with self.assertRaises(ValueError):live_grant()
    def test_wrong_parent_span_or_catalog_ledger(self):
        for key,value in (('parent_byte_start',1),('parent_selected_ids',[1]),('admission_ledger_sha','0'*64),('raw_sha','0'*64)):
            c=copy.deepcopy(self.c[0]);c['events'][0][key]=value
            with self.assertRaises(ValueError):verify_catalog(c,self.p[0],3669)
    def test_equal_source_frames_different_physical_occurrence_pins(self):
        a=bind(self.c[0],self.q,self.t,self.e[0],self.r)
        f=[x for x in a['frames']if x['kind']=='source'and x['role']=='A']
        self.assertEqual(len(f),2);self.assertEqual(f[0]['input_sha'],f[1]['input_sha'])
        self.assertEqual(f[0]['source_occurrence'],f[1]['source_occurrence'])
        self.assertNotEqual(f[0]['frame_pin'],f[1]['frame_pin'])
        motor=a['frames'][-1];self.assertEqual(motor['source_occurrence'],f[0]['source_occurrence']);self.assertNotEqual(motor['frame_pin'],f[0]['frame_pin'])
if __name__=='__main__':unittest.main()
