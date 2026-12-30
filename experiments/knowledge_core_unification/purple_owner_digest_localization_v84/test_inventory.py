import unittest,torch,gzip,json,tempfile
from pathlib import Path
from run import inventory
from compare import compare,compare_files,stream
from ziwago.organism.trainer_handoff import data_sha256 as hash
def snap(tree):
    rows=inventory(tree,hash)
    return dict(label='post',owner_paths=len(rows),tensor_leaves=sum(r['type']=='tensor'for r in rows),rows=rows,
        full_owner_digest=hash(tree),root_digests={k:hash(v)for k,v in tree.items()},W_digest=hash(tree['W']),tick=240)
class Test(unittest.TestCase):
    def tree(self):
        return {'W':torch.ones(2,3),'core':{'observed_at':'2026-12-30T12:52:01+00:00','other':[1,2]},'rng':(1,2)}
    def test_exact_parity(self):
        a,b=self.tree(),self.tree();r=compare(snap(a),snap(b));self.assertTrue(r['strict_owner_parity']);self.assertFalse(r['mismatches'])
    def test_observed_at_only_never_pass(self):
        a,b=self.tree(),self.tree();b['core']['observed_at']='2026-12-30T12:52:04+00:00'
        r=compare(snap(a),snap(b));self.assertFalse(r['strict_owner_parity']);self.assertEqual(r['mismatch_counts'],{'observed_at':1});self.assertTrue(r['exact_observed_at_only'])
    def test_actual_tensor_and_structure_diff(self):
        a,b=self.tree(),self.tree();b['W'][0,0]=2;b['core']['other'].append(3)
        r=compare(snap(a),snap(b));self.assertFalse(r['strict_owner_parity']);self.assertEqual(r['tensor_mismatch'],1);self.assertFalse(r['exact_observed_at_only'])
    def test_signed_zero_and_integer_keys(self):
        a,b=self.tree(),self.tree();a['core'][1]=-0.;b['core'][1]=0.
        r=compare(snap(a),snap(b));self.assertFalse(r['strict_owner_parity']);self.assertEqual(len(r['mismatches']),1)
    def test_stream_exact_and_truncated(self):
        a,b=self.tree(),self.tree();b['core']['observed_at']='2026-12-30T12:52:05+00:00'
        # Native writer places rows last.
        def dump(x,p):
            q=snap(x);rows=q.pop('rows');q['rows']=rows
            with gzip.open(p,'wt')as f:json.dump(q,f,separators=(',',':'))
        with tempfile.TemporaryDirectory()as d:
            pa=Path(d)/'a.gz';pb=Path(d)/'b.gz';dump(a,pa);dump(b,pb)
            self.assertEqual(compare(snap(a),snap(b)),compare_files(pa,pb))
            with gzip.open(pb,'wt')as f:f.write('{"label":"post","rows":[{"path":[]}')
            h,r=stream(pb)
            with self.assertRaises(ValueError):list(r)
if __name__=='__main__':unittest.main()
