import os,gzip,json,copy,unittest
from audit import inspect,status,one
class ActualAdversarial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ['P77_RAW']
        cls.p={}
        with gzip.open(path,'rb')as f:
            for l in f:
                x=json.loads(l)
                if x.get('stage')=='panel' and x['tag']=='ordinary' and x['key']in ('neg-unknown-person','neg-conflicting-relation','held-0-0-receiver'):
                    cls.p[x['key']]=x
        assert len(cls.p)==3
    def row(self,key='neg-unknown-person'):return copy.deepcopy(self.p[key])
    def test_exact_native_negative_no_row(self):
        r=inspect(self.row());self.assertIsNone(r['selected_row']);self.assertFalse(r['selected_row_authority'])
        self.assertEqual(len(r['actual_decisions']),2)
    def test_corrupt_selected_q_bytes_refused(self):
        x=self.row();q=one(x['events'],'selected_query')['q'];q['b64']='AAAA'
        with self.assertRaises(ValueError):inspect(x)
    def test_false_row_authority_refused(self):
        x=self.row();q=one(x['scoped'],'relation_selected');q['authority']=True;q['row']=0
        with self.assertRaises(ValueError):inspect(x)
    def test_false_transport_output_authority_refused(self):
        x=self.row();one(x['scoped'],'relation_token_transport','pos',0)['source_authority']=True
        with self.assertRaises(ValueError):inspect(x)
    def test_fake_trace_cue_refused(self):
        x=self.row();one(x['scoped'],'relation_apical_cue','pos',0)['cue_sha']='invented'
        with self.assertRaises(ValueError):inspect(x)
    def test_wrong_score_winner_refused(self):
        x=self.row();one(x['scoped'],'relation_token_result','pos',0)['raw_winner']=7
        with self.assertRaises(ValueError):inspect(x)
    def test_wrong_actual_prefix_refused(self):
        x=self.row();one(x['scoped'],'relation_token_result','pos',1)['prefix']=[1]
        with self.assertRaises(ValueError):inspect(x)
    def test_wrong_clock_refused(self):
        x=self.row();one(x['scoped'],'relation_token_result','pos',1)['clock_before']+=1
        with self.assertRaises(ValueError):inspect(x)
    def test_false_qualified_edge_not_inferred(self):
        x=inspect(self.row('neg-conflicting-relation'))
        self.assertTrue(x['selected_row_authority'])
        self.assertEqual(x['positions'][0]['fact_permit'],'CONFLICT')
        self.assertEqual(x['positions'][0]['edge'],'NOT_REACHED')
    def test_exact_fact_trace_native_read_path(self):
        x=inspect(self.row('held-0-0-receiver'))
        self.assertTrue(all(p['edge']=='OBSERVED_CHECKPOINT_PATH' and p['prefix_status']=='NATIVE_TRACE_VALID' for p in x['positions']))
    def test_unknown_edge_never_inferred(self):
        r=status(dict(trace_status='no_authority',row=None,reason='no_current_qualified_fact'))
        self.assertEqual(r['edge'],'OBSERVED_CHECK_REFUSED_EXACT_STATUS_UNASSESSED')
if __name__=='__main__':unittest.main()
