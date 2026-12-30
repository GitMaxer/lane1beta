"""Synthetic transport envelope fault tests; native owner replay separate."""
import unittest,tempfile,json,hashlib
from pathlib import Path
import zstandard as zstd
from transport import *

class TransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.capture=self.root/'capture';self.capture.mkdir()
        self.raw=(b'\x00'*8192+b'actual-legacy-fixture-bytes'+bytes(range(256)))*4
        (self.capture/'native_legacy.pt').write_bytes(self.raw)
        self.owner='1'*64;stamp='2026-01-01T00:00:00.123456+00:00'
        self.meta={'native_file_sha':sha(self.raw),'native_file_size':len(self.raw),'native_source_sha':'2'*64,'tokenizer_sha':'3'*64,
            'checkpoint_schema_version':'ziwago.checkpoint.v16.2','native_owner':{'strict_owner_sha':self.owner,'records_sha':'4'*64,'runtime_version':19,
                'provenance':[{'index':i,'observed_at':stamp,'record':{'observed_at':stamp,'pair_id':str(i)}}for i in range(12)]}}
        (self.capture/'owner_metadata.json').write_bytes(jam(self.meta))
        for mode in MODES:
            d=self.capture/('attachments_'+mode);d.mkdir()
            for i,n in enumerate(ATTACHMENTS):(d/n).write_bytes((mode+':'+n).encode())
    def tearDown(self):self.tmp.cleanup()
    def build(self,mode='compact'):
        d=self.root/('packed_'+mode);v=pack(self.capture,d,mode);return d,v
    def test_exact_native_legacy_roundtrip_both_modes(self):
        for mode in MODES:
            d,v=self.build(mode);target=self.root/(mode+'.pt');m,meta=unpack(d,target,v['manifest_pin'],self.owner)
            self.assertEqual(target.read_bytes(),self.raw);self.assertEqual(meta,self.meta)
            self.assertEqual(m['native_plain']['sha256'],sha(self.raw))
    def test_external_manifest_and_owner_pins_required(self):
        d,v=self.build();target=self.root/'bad.pt'
        for a,b in [('0'*64,self.owner),(v['manifest_pin'],'0'*64)]:
            with self.assertRaises(ValueError):unpack(d,target,a,b)
            self.assertFalse(target.exists())
    def test_native_transport_and_attachment_corruption_refused(self):
        d,v=self.build();target=self.root/'bad.pt';n=d/'attachments'/ATTACHMENTS[0];old=n.read_bytes();n.write_bytes(old+b'!')
        with self.assertRaises(ValueError):unpack(d,target,v['manifest_pin'],self.owner)
        self.assertFalse(target.exists());n.write_bytes(old)
        p=d/'native.pt.zst';raw=bytearray(p.read_bytes());raw[len(raw)//2]^=1;p.write_bytes(raw)
        with self.assertRaises(ValueError):unpack(d,target,v['manifest_pin'],self.owner)
        self.assertFalse(target.exists())
    def test_unexpected_member_and_existing_target_refused(self):
        d,v=self.build();target=self.root/'already.pt';target.write_bytes(b'untouched')
        with self.assertRaises(ValueError):unpack(d,target,v['manifest_pin'],self.owner)
        self.assertEqual(target.read_bytes(),b'untouched');target.unlink()
        (d/'unexpected').write_text('x')
        with self.assertRaises(ValueError):unpack(d,target,v['manifest_pin'],self.owner)
        self.assertFalse(target.exists())
    def test_rehashed_wrong_compressed_plain_fails_bound_and_atomic_target(self):
        d,v=self.build();target=self.root/'bad.pt';p=d/'native.pt.zst'
        p.write_bytes(zstd.ZstdCompressor().compress(self.raw+b'oversized'))
        m=v['manifest'];m['native_transport']=info(p,MAX_NATIVE);raw=jam(m);(d/'manifest.json').write_bytes(raw)
        with self.assertRaises(ValueError):unpack(d,target,sha(raw),self.owner)
        self.assertFalse(target.exists());self.assertEqual(list(self.root.glob('.p93-restore-*')),[])
    def test_rehashed_wrong_schema_or_metadata_version_refused(self):
        d,v=self.build();target=self.root/'bad.pt';m=v['manifest'];m['schema']='different';raw=jam(m);(d/'manifest.json').write_bytes(raw)
        with self.assertRaises(ValueError):unpack(d,target,sha(raw),self.owner)
        self.assertFalse(target.exists())
    def test_manifest_owner_record_timestamp_coverage(self):
        d,v=self.build();target=self.root/'bad.pt';mp=d/'owner_metadata.json';meta=json.loads(mp.read_bytes());meta['native_owner']['provenance'][0]['observed_at']='changed'
        mp.write_bytes(jam(meta));m=v['manifest'];m['owner_metadata']=info(mp,MAX_METADATA);raw=jam(m);(d/'manifest.json').write_bytes(raw)
        with self.assertRaises(ValueError):unpack(d,target,sha(raw),self.owner)
        self.assertFalse(target.exists())

if __name__=='__main__':unittest.main()
