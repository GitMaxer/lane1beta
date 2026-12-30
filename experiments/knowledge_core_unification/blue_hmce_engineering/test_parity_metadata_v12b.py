import sys,unittest,copy
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
import torch
from ziwago.organism.trainer_handoff import data_sha256
from parity_metadata_v12b import training_parity_fingerprint
class Tests(unittest.TestCase):
    def snap(self):
        return dict(core=dict(W=torch.arange(16.),language_memory_records=[dict(pair_id='a',observed_at='2026-12-30T05:23:15.763100+00:00',split='train',training_status='fully_trained',prompt='literal',response='hidden')]),rng={'torch':torch.arange(10,dtype=torch.uint8)},organism_python_rng={'x':34},other_timestamp='must stay exact')
    def test_only_exact_path_normalized(self):
        a=self.snap();b=copy.deepcopy(a);b['core']['language_memory_records'][0]['observed_at']='2026-12-30T05:23:19.763100+00:00'
        x=training_parity_fingerprint(a,['a'],data_sha256);y=training_parity_fingerprint(b,['a'],data_sha256)
        self.assertNotEqual(x['raw_owner'],y['raw_owner']);self.assertEqual(x['normalized_owner'],y['normalized_owner'])
        self.assertEqual(x['raw_rng'],y['raw_rng']);self.assertEqual(x['normalized_provenance'],y['normalized_provenance'])
        self.assertNotEqual(x['timestamps'],y['timestamps'])
        self.assertNotEqual(a['core']['language_memory_records'][0]['observed_at'],b['core']['language_memory_records'][0]['observed_at'])
        for mutate in (lambda b:b['core']['W'].add_(1.),lambda b:b['core']['language_memory_records'][0].update(response='wrong'),
                       lambda b:b['rng']['torch'].zero_(),lambda b:b.update(other_timestamp='changed')):
            c=copy.deepcopy(b);mutate(c);z=training_parity_fingerprint(c,['a'],data_sha256);self.assertNotEqual(x['normalized_owner'],z['normalized_owner'])
    def test_invalid_fails(self):
        a=self.snap()
        with self.assertRaises((ValueError,RuntimeError)):training_parity_fingerprint(a,['other'],data_sha256)
        a['core']['language_memory_records'][0]['observed_at']='2026-12-30T05:23:15'
        with self.assertRaises((ValueError,RuntimeError)):training_parity_fingerprint(a,['a'],data_sha256)
if __name__=='__main__':unittest.main()
