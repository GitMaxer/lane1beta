import copy,gzip,hashlib,json,sys,tempfile,unittest
from pathlib import Path
from donor_witness_adapter import raw_error
from export_cold_fields_v12f import durable_export
raw=Path(sys.argv.pop(1))
with raw.open() as f:
    z=next(r for l in f if (r:=json.loads(l))['stage']=='phase_pair')
r=z['teacher']['writer'][0]
def sample():
    own='a'*64;other='b'*64;root='c'*64
    cold=dict(raw_owner=own,field_merkle=root,n=1,fields={'[]':dict(kind='dict',n=0,sha=root)})
    a=dict(owner=other,W='d'*64,tick=5,updates=3);b=dict(a,owner=own)
    diff=dict(non_timestamp_differences=[dict(path=['core','_apical_episode_cache'])],reviewed_timestamp_differences=[])
    return cold,a,b,diff
class T(unittest.TestCase):
    def test_actual_error(self):self.assertEqual(hashlib.sha256(raw_error(r)).hexdigest(),r['error_sha'])
    def test_reject_error_hash(self):
        with self.assertRaises(RuntimeError):raw_error(dict(r,error_sha='0'*64))
    def test_reject_target(self):
        with self.assertRaises(RuntimeError):raw_error(dict(r,target_col=r['target_col']+1))
    def test_export_canonical(self):
        a,b,c,d=sample()
        with tempfile.TemporaryDirectory()as tmp:
            out=Path(tmp);ix=durable_export(out,a,b,c,d);actual=gzip.decompress((out/ix['file']).read_bytes());expect=json.dumps(a,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            self.assertEqual(actual,expect);self.assertEqual(ix['raw_sha'],hashlib.sha256(expect).hexdigest())
            with self.assertRaises(FileExistsError):durable_export(out,a,b,c,d)
    def test_export_reject_noncache(self):
        a,b,c,d=sample();d['non_timestamp_differences']=[dict(path=['core','mesh'])]
        with tempfile.TemporaryDirectory()as tmp:
            out=Path(tmp)
            with self.assertRaises(RuntimeError):durable_export(out,a,b,c,d)
            self.assertFalse(any(out.iterdir()))
    def test_export_reject_wrongW(self):
        a,b,c,d=sample();c['W']='e'*64
        with tempfile.TemporaryDirectory()as tmp:
            with self.assertRaises(RuntimeError):durable_export(Path(tmp),a,b,c,d)
if __name__=='__main__':unittest.main()
