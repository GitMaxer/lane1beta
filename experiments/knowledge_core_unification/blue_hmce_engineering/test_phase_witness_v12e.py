import json,os,tempfile,unittest
from pathlib import Path
import torch
from typed_geometry import sha,canon
from owner_diff_v12c import snapshot_fields
from run_phase_witness_v12e import *
from ziwago.organism.trainer_handoff import data_sha256
from types import SimpleNamespace
ROOT=HERE.parents[2];RAW=Path(os.environ.get('V12D_RAW',str(ROOT.parent/'lane1-hmce-v12d/results/3601.jsonl')));P12=BASE/'blue_hmce_performance/P12/result.json'
class T(unittest.TestCase):
    def test_exact_cold_subtree_no_other_state(self):
        old=dict(core=dict(_apical_episode_cache=dict(memory_stamp=[1,2],trace=[3]),W=torch.arange(4.)),rng={'t':3});new=dict(core=dict(_apical_episode_cache=None,W=torch.arange(4.)),rng={'t':3})
        a,b=(snapshot_fields(x,data_sha256)for x in (old,new));d=cold_diff_only(a,b);self.assertGreater(len(d['non_timestamp_differences']),1)
        new['rng']['t']=4
        with self.assertRaises((ValueError,RuntimeError)):cold_diff_only(a,snapshot_fields(new,data_sha256))
    def test_actual_independent_p12_terminal_gate(self):
        z=p12_gate(RAW,P12,P12_SHA);self.assertFalse(z['raw_strict_parity_waived']);self.assertEqual(z['v12d_raw_sha'],RAW_V12D_SHA);self.assertEqual(len(z['gates']),9)
        with self.assertRaises((ValueError,RuntimeError)):p12_gate(RAW,P12,'0'*64)
        with self.assertRaises((ValueError,RuntimeError)):p12_gate(RAW,None,None)
        with tempfile.TemporaryDirectory()as d:
            x=Path(d)/'fake.json';r=json.loads(P12.read_bytes());r['terminal']['raw_strict_parity_waived']=True;x.write_text(json.dumps(r))
            with self.assertRaises((ValueError,RuntimeError)):p12_gate(RAW,x,sha(x.read_bytes()))
    def test_actual_archived_first_free_read_join(self):
        with RAW.open()as f:
            for l in f:
                x=json.loads(l)
                if x['stage']=='panel' and x['panel']['ranks'][0]['eventful']:
                    p=x['panel'];break
            else:self.fail('archived eventful panel missing')
        n=SimpleNamespace(data_sha256=data_sha256);q=first_free(n,p);self.assertEqual(len(base64.b64decode(q['read_b64'])),516*4)
        p['ranks'][0]['feature_sha256']='0'*64
        with self.assertRaises((ValueError,RuntimeError)):first_free(n,p)
if __name__=='__main__':unittest.main()
