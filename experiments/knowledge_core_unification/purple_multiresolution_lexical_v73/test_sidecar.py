"""Focused actual-byte codec + pure detached sidecar tests; no physical runtime."""
from dataclasses import replace
import hashlib,json,os,struct,unittest
from pathlib import Path
import numpy as np
from sidecar import *
import compact
from ziwago.app import tokenizer as nt


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assets=Path(os.environ['P73_GPT2_ASSETS']);cls.codec=Codec(assets/'vocab.json',assets/'merges.txt')
        nt._init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'))
        cls.byte_map={b:i for i,b in enumerate(cls.codec._bytes)if len(b)==1}
    def byte_ids(self,b):return [self.byte_map[bytes([x])]for x in b]
    def canonical(self,text,mode='exact'):
        t=' '+text.strip()if mode=='flat_prefix'else text
        v,m,c=nt._worker_bpe_state();out=[]
        for p in nt._GPT2_PAT.findall(t):out.extend(nt._bpe_encode_piece(p,v,m,c))
        return out
    def side(self,text,mode='exact',scope='source',bytewise=False):
        t=' '+text.strip()if mode=='flat_prefix'else text
        ids=self.byte_ids(t.encode())if bytewise else self.canonical(text,mode)
        return Sidecar(self.codec,ids,text.encode(),mode,scope)
    def test_partial_utf8_token_not_text_and_complete_scalar_available(self):
        z=self.side('П',bytewise=True);t=z.ticket_fixture()
        for i in range(2):
            v=z.resolve(z.ref('token',i,t),t);self.assertIsNone(v.text);self.assertFalse(v.scalar_aligned)
            with self.assertRaises(ValueError):z.by_range(i,i+1,'scalar',t)
        self.assertEqual(z.resolve(z.ref('scalar',0,t),t).text,'П')
        self.assertEqual(z.resolve(z.ref('scalar',0,t),t).token_ids,z.ids)
    def test_leading_space_inside_native_token_cannot_export_word_only(self):
        z=self.side('name','flat_prefix');t=z.ticket_fixture();self.assertEqual(z.presented,b' name')
        v=z.resolve(z.ref('lexeme',0,t),t);self.assertEqual(v.raw,b'name');self.assertEqual(v.original_range,(0,4))
        self.assertIsNone(v.token_ids)
        with self.assertRaises(ValueError):z.by_range(v.start,v.end,'token',t)
    def test_grapheme_vs_scalar_refusal(self):
        z=self.side('e\u0301',bytewise=True);t=z.ticket_fixture()
        self.assertEqual(len(z.grapheme_spans),1);self.assertEqual(len(z.scalar_spans),2)
        self.assertEqual(z.by_range(0,1,'scalar',t).text,'e')
        with self.assertRaises(ValueError):z.by_range(0,1,'grapheme',t)
        with self.assertRaises(ValueError):z.by_range(0,1,'lexeme',t)
    def test_mixed_unicode_partition_and_intersections(self):
        raw='Петър 🇧🇬 👩🏽\u200d💻 e\u0301 日本語 क्\u200dष'
        z=self.side(raw,bytewise=True);t=z.ticket_fixture()
        for layer in ('token','scalar','grapheme','unit'):
            vals=[z.resolve(z.ref(layer,j,t),t)for j in range(len(z.layer(layer)))]
            self.assertEqual(b''.join(v.raw for v in vals),raw.encode())
            self.assertTrue(all(z.piece_bytes(v.token_slices)==v.raw for v in vals))
        self.assertLess(len(z.grapheme_spans),len(z.scalar_spans))
    def test_no_invented_original_from_trimmed_prefix(self):
        z=self.side('\u00a0  name\t\r\n','flat_prefix');t=z.ticket_fixture()
        self.assertEqual(z.presented,b' name');self.assertEqual(z.original,'\u00a0  name\t\r\n'.encode())
        self.assertIsNone(z.by_range(0,1,'raw',t).original_range)
        self.assertEqual(z.by_range(1,5,'lexeme',t).original_range,(4,8))
        y=Sidecar(self.codec,z.ids,None,'presented_only','provided');self.assertIsNone(y.original)
        self.assertIsNone(y.resolve(y.ref('lexeme',0,y.ticket_fixture()),y.ticket_fixture()).original_range)
        self.assertEqual(y.token_stream_sha,z.token_stream_sha)
        self.assertNotEqual(y.packet_pin,z.packet_pin)
    def test_occurrence_same_interval_across_views_and_distinct_repeats(self):
        z=self.side('word word');t=z.ticket_fixture();v=[z.resolve(z.ref('lexeme',j,t),t)for j in range(2)]
        self.assertEqual(v[0].content_sha,v[1].content_sha);self.assertNotEqual(v[0].record_occurrence_sha,v[1].record_occurrence_sha)
        for x in v:self.assertEqual(x.record_occurrence_sha,z.by_range(x.start,x.end,'lexeme',t).record_occurrence_sha)
        replay=self.side('word word');foreign=self.side('word word',scope='other')
        self.assertEqual(replay.packet(),z.packet());self.assertNotEqual(foreign.packet_pin,z.packet_pin)
    def test_exact_identity_never_normalized_even_soft_collision(self):
        for a,b in [('café','cafe\u0301'),('Cafe','cafe'),('Mira','Мira'),('Ａ','A')]:
            x=self.side(a);y=self.side(b);self.assertNotEqual(x.source_content_sha,y.source_content_sha);self.assertNotEqual(x.token_stream_sha,y.token_stream_sha)
        x,y=self.side('café'),self.side('cafe\u0301');tx=x.ticket_fixture();ty=y.ticket_fixture()
        np.testing.assert_array_equal(x.orthographic(x.ref('lexeme',0,tx),tx),y.orthographic(y.ref('lexeme',0,ty),ty))
    def test_same_byte_alternate_tokenization_not_collapsed(self):
        x=self.side('hello');y=self.side('hello',bytewise=True)
        self.assertEqual(x.presented_sha,y.presented_sha);self.assertEqual(x.source_content_sha,y.source_content_sha)
        self.assertNotEqual(x.token_stream_sha,y.token_stream_sha);self.assertNotEqual(x.packet_pin,y.packet_pin)
    def test_invalid_unicode_control_and_extent_refused(self):
        for raw in (b'\xd0',b'\x90',b'\xed\xa0\x80',b'\xc0\x80',b'\xff'):
            with self.assertRaises(ValueError):Sidecar(self.codec,self.byte_ids(raw),None,'presented_only','x')
        for ids in ([50256],[50257],[-1],[True],[],[0]*4097):
            with self.assertRaises(ValueError):Sidecar(self.codec,ids,None,'presented_only','x')
        with self.assertRaises(ValueError):Sidecar(self.codec,[0],b'different','exact','x')
    def test_scope_and_piece_forgery_refused(self):
        z=self.side('hello');t=z.ticket_fixture();r=z.ref('lexeme',0,t);v=z.resolve(r,t)
        for wrong in (replace(t,scope='other'),replace(t,packet_pin='0'*64)):
            with self.assertRaises(ValueError):z.resolve(r,wrong)
        for wrong in (replace(r,end=0),replace(r,index=True),replace(r,scope='other')):
            with self.assertRaises(ValueError):z.resolve(wrong,t)
        p=v.token_slices[0]
        for fake in (replace(p,token_id=0),replace(p,token_ordinal=10),replace(p,local_end=1000)):
            with self.assertRaises(ValueError):z.piece_bytes((fake,))
    def test_canonical_rehash_payload_and_metadata_refused(self):
        z=self.side('hello');t=z.ticket_fixture();data=z.packet();body=data[:-32];p=len(MAGIC)+4;n=int.from_bytes(body[len(MAGIC):p],'big')
        h=json.loads(body[p:p+n]);h['content_sha']='0'*64;hdr=jam(h);bad=MAGIC+len(hdr).to_bytes(4,'big')+hdr+body[p+n:];bad+=hashlib.sha256(bad).digest()
        with self.assertRaises(ValueError):Sidecar.restore(self.codec,bad,replace(t,packet_pin=bad[-32:].hex()))
        self.assertEqual(Sidecar.restore(self.codec,data,t).packet(),data)
    def test_compact_exact_original_and_foreign_receipt(self):
        for mode in ('exact','flat_prefix'):
            z=self.side('\t café \u2003',mode);t=z.ticket_fixture();data=compact.pack(z)
            self.assertEqual(compact.restore(self.codec,data,t).packet(),z.packet())
            self.assertLess(len(data),len(z.packet()))
            with self.assertRaises(ValueError):compact.restore(self.codec,data,replace(t,packet_pin='0'*64))
            body=bytearray(data[:-32]);body[len(compact.MAGIC)+2]^=1;bad=bytes(body)+hashlib.sha256(body).digest()
            with self.assertRaises(ValueError):compact.restore(self.codec,bad,t)
    def test_immutable_scope_ids_and_codec(self):
        z=self.side('word');p=z.packet()
        for obj,key,value in ((z,'ids',(1,)),(z,'scope','forged'),(z,'packet_pin','0'*64),(self.codec,'pin','0'*64)):
            with self.assertRaises(AttributeError):setattr(obj,key,value)
        self.assertEqual(z.packet(),p)
    def test_coarse_lexical_typing_without_semantics(self):
        z=self.side('Mira abc123 １２３ Ира');t=z.ticket_fixture()
        v=[z.resolve(z.ref('lexeme',i,t),t)for i in range(len(z.lexemes))]
        self.assertEqual([x.lexical_type for x in v],['alphabetic','alphanumeric','numeric','alphabetic'])
        self.assertEqual(v[-1].scripts,('Cyrillic',))
        self.assertEqual(z.resolve(z.ref('token',0,t),t).lexical_type,None)

    def test_complete_lexeme_soft_hint_only(self):
        z=self.side('Петaр !');t=z.ticket_fixture();v=z.resolve(z.ref('lexeme',0,t),t)
        self.assertEqual(v.scripts,('Cyrillic','Latin'));self.assertEqual(z.orthographic(z.ref('lexeme',0,t),t).shape,(64,))
        with self.assertRaises(ValueError):z.orthographic(z.ref('token',0,t),t)

if __name__=='__main__':unittest.main()
