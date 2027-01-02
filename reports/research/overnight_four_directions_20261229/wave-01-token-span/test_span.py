import json,lzma,unittest,unicodedata
from pathlib import Path
from span import raw_bytes,recover,spans
from ziwago.app.tokenizer import _GPT2_BYTE_ENCODER
def read(n):
    p=Path(__file__).with_name(n+'.json')
    return json.loads(p.read_bytes() if p.exists() else lzma.decompress(p.with_suffix('.json.xz').read_bytes()))
class SpanUnit(unittest.TestCase):
    def test_strict_multibyte(self):
        raw={i:_GPT2_BYTE_ENCODER[b] for i,b in enumerate('猫'.encode())}
        self.assertEqual(recover(raw,[0,1,2]),('猫'.encode(),'猫'))
        with self.assertRaises(UnicodeDecodeError):recover(raw,[0])
    def test_special_invalid(self):
        for ids in ([50256],[999],[True],[]):
            with self.subTest(ids=ids),self.assertRaises(ValueError):recover({50256:'x',1:'x'},ids)
    def test_graphemes_preserved(self):
        s='  cafe\u0301 👩‍🔬 हाँ -7'
        out=spans(s)
        self.assertEqual(''.join(x[1] for x in out),s)
        self.assertIn(('symbol','👩‍🔬'),out)
        self.assertIn(('lexical','cafe\u0301'),out)
    def test_nfc_identity_not_silent(self):
        a,b='café','cafe\u0301'
        self.assertEqual(unicodedata.normalize('NFC',a),unicodedata.normalize('NFC',b))
        self.assertNotEqual(a.encode(),b.encode())
class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first=read('receipt');cls.follow=read('followup_receipt')
    def test_all_byte_coverage(self):
        a=self.first['rows'];self.assertEqual(len(a),108)
        self.assertTrue(all(x['span_source_key_distinct'] for x in a))
        for x in a:
            for y in x['inputs']:
                ranges=y['span']['spans'];self.assertEqual(ranges[0]['start'],0)
                self.assertEqual(ranges[-1]['end'],y['full_bytes'])
                self.assertTrue(all(a['end']==b['start'] for a,b in zip(ranges,ranges[1:])))
                self.assertTrue(y['span_same_bytes_exact'])
    def test_filtered_loss(self):
        r=[x for x in self.first['rows'] if not x['unicode_equivalent']]
        self.assertEqual(len(r),102)
        self.assertEqual(sum(x['filtered_equal'] and x['filtered_nonempty'] for x in r),68)
        self.assertEqual(sum(x['full']['shared'] for x in r),65)
        self.assertEqual(sum(x['span']['shared'] for x in r),12)
    def test_guard_and_same_source(self):
        r=[x for x in self.follow['guard'] if not x['unicode_equivalent']]
        self.assertTrue(all(not x['contrast']['shared'] and x['contrast']['old_intact'] for x in r))
        self.assertEqual(sum(x['contrast']['deferred'] for x in r),12)
        self.assertTrue(all(x['same_bytes']['shared'] and x['same_bytes']['old_intact'] for x in self.follow['guard']))
    def test_physical(self):
        self.assertEqual(self.follow['physical_ticks'],64)
        self.assertEqual(len(self.follow['physical']),8)
        self.assertTrue(all(not x['native_equal'] and x['span_equal'] for x in self.follow['physical']))
        for x in self.follow['physical']:
            a=x['arms']['native_canonical']['rows'];b=x['arms']['native_bytes']['rows']
            self.assertTrue(all(i['ec']!=j['ec'] and i['ca3']!=j['ca3'] for i,j in zip(a,b)))
if __name__=='__main__':unittest.main()
