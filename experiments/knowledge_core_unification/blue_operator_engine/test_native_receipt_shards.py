import base64,hashlib,json,lzma,tempfile,unittest
from pathlib import Path
import struct
from .native_receipt_shards import compact,expand,pack_shards,rebuild

def arr(v,shape):
    raw=struct.pack('<'+'f'*len(v),*v)
    return dict(shape=shape,data=base64.b64encode(raw).decode(),sha256=hashlib.sha256(raw).hexdigest())
class TestShards(unittest.TestCase):
    def test_typed_dedup_shape_integrity(self):
        a=arr([1.,-0.,2.,3.],[2,2]);b=arr([1.,-0.,2.,3.],[4])
        d={'a':a,'rows':[a,b,{'text':'independent'}]}
        p=compact(d);self.assertEqual(len(p['typed_payloads']),1);self.assertEqual(p['typed_references'],3)
        self.assertEqual(expand(p),d)
        self.assertEqual(expand(compact(d,shuffle=True)),d)
    def test_shard_roundtrip_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);s=d/'source.xz';m=d/'test_manifest.json'
            raw={'a':arr([1.,2.,3.,4.],[4]),'x':[1,2.1,False,None]};s.write_bytes(lzma.compress(json.dumps(raw).encode()))
            p=pack_shards(s,m,max_bytes=64)
            self.assertTrue(all(x['nbytes']<=64 for x in p['parts']))
            self.assertEqual(rebuild(m),raw)
            f=d/p['parts'][0]['path'];b=f.read_bytes();f.write_bytes(bytes([b[0]^1])+b[1:])
            with self.assertRaises(ValueError):rebuild(m)
    def test_reject_bad_typed_sha(self):
        a=arr([1.,2.],[2]);a['sha256']='bad'
        with self.assertRaises(ValueError):compact([a])
if __name__=="__main__":unittest.main()
