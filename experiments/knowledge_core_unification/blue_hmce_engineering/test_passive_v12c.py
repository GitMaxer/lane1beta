import sys,unittest,copy
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE.parents[2]),str(HERE.parent/'next_native')]
import torch
from test_acquisition_v12 import _FakeMoE,_out
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256
from compact_v7 import compact_inventory
from passive_acquisition_v12c import PassiveScope
from owner_diff_v12c import snapshot_fields,diff_fields
from parity_metadata_v12b import training_parity_fingerprint
torch.set_num_threads(1)
class Tests(unittest.TestCase):
    def create(self,eventless=False):
        l=SpikingLanguageLoop(_FakeMoE(),seed=13,learning_rate=.2);l.ensure_tokens([101,102])
        o=_out();o.language_onset=True
        for f in o.zone_event_frames:
            f.active_zone_ids=(0,)
            if eventless:f.mesh_winner_zones.fill_(-1);f.mesh_final_source=torch.full((1,32),-2,dtype=torch.long)
        return l,o
    def test_original_native_teacher_exact_state_and_receipt(self):
        for eventless in (False,True):
            a,x=self.create(eventless);b,y=self.create(eventless);a.predict(x,a.token_ids);r=a.learn(x,102,a.token_ids)
            s=compact_inventory('badge')[0]
            with PassiveScope(b,{'L':s})as scope:
                self.assertNotIn('_learn_token',vars(b));scope.prepared(s,(101,102));b.predict(y,b.token_ids)
                with scope.teacher(y,102,0,'L',1.):
                    z=b.learn(y,102,b.token_ids);scope.result(z)
                self.assertNotIn('_learn_token',vars(b))
            self.assertEqual(r,z);self.assertEqual(data_sha256(a.export_state_dict()),data_sha256(b.export_state_dict()))
            k=scope.rows[0]
            self.assertEqual(k['candidate_status'],'passive_unmodified_native_writer')
            if eventless:self.assertEqual(k['w_before'],k['w_after'])
            else:self.assertEqual(k['delta_certificate']['expected_after'],k['w_after'])
    def test_fieldwise_exact_paths_and_metadata_exclusion(self):
        a=dict(core=dict(W=torch.arange(16.),language_memory_records=[dict(pair_id='a',observed_at='2026-12-30T03:21:15+00:00',split='train',training_status='fully_trained',prompt='literal')]),
               rng=dict(torch=torch.arange(8,dtype=torch.uint8)),organism_python_rng={'p':1},other=dict(timestamp='different branch'))
        b=copy.deepcopy(a);b['core']['language_memory_records'][0]['observed_at']='2026-12-30T03:22:15+00:00'
        x,y=snapshot_fields(a,data_sha256),snapshot_fields(b,data_sha256);p=training_parity_fingerprint(a,['a'],data_sha256)
        d=diff_fields(x,y,[r['path']for r in p['timestamps']])
        self.assertTrue(d['exact_non_timestamp_fields']);self.assertEqual(len(d['reviewed_timestamp_differences']),1);self.assertNotEqual(x['raw_owner'],y['raw_owner'])
        b['core']['W'][0]=1.;b['other']['timestamp']='mutated unrelated';b['rng']['torch'][0]=3
        d=diff_fields(x,snapshot_fields(b,data_sha256),[r['path']for r in p['timestamps']])
        self.assertFalse(d['exact_non_timestamp_fields']);self.assertEqual({tuple(r['path'])for r in d['non_timestamp_differences']},{('core','W'),('other','timestamp'),('rng','torch')})
    def test_signed_zero_dtype_and_container_shape(self):
        a={'k':[torch.zeros(2,dtype=torch.float32)],42:-0.};b={'k':[torch.zeros(2,dtype=torch.float64),None],42:0.}
        d=diff_fields(snapshot_fields(a,data_sha256),snapshot_fields(b,data_sha256),[])
        self.assertFalse(d['exact_non_timestamp_fields']);self.assertGreaterEqual(len(d['non_timestamp_differences']),3)
if __name__=='__main__':unittest.main()
