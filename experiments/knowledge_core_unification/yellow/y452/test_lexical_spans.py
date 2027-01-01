import unittest
from pathlib import Path
from hashlib import sha256
import numpy as np
import os
from ziwago.app import tokenizer as t
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
if __package__:
 from .lexical_spans import LexicalTokenizer,plan_spans,tokenizer_digest,policy_digest
else:
 from lexical_spans import LexicalTokenizer,plan_spans,tokenizer_digest,policy_digest

ASSETS=Path(os.environ.get('Y452_ASSETS','/workspace/scratch/b29c63c93a9b/lane1beta-yellow'))

class TokenOnly:
 CONTENT_STOP=Flat.CONTENT_STOP
 encode_text=Flat.encode_text
 clause_content_ids=Flat.clause_content_ids
 def decode_token(self,i):return bytes(t._GPT2_BYTE_DECODER[c] for c in self.inv[i]).decode('utf-8',errors='replace')

class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  vp=ASSETS/'data/gpt2/vocab.json';mp=ASSETS/'data/gpt2/merges.txt';t._init_bpe_worker(str(vp),str(mp));v,_,_=t._worker_bpe_state()
  cls.obj=TokenOnly();cls.obj.inv={i:s for s,i in v.items()};cls.assets=(sha256(vp.read_bytes()).hexdigest(),sha256(mp.read_bytes()).hexdigest())
  cls.contract=LexicalTokenizer(cls.obj.inv,t._GPT2_BYTE_DECODER,Flat.CONTENT_STOP,asset_sha=cls.assets)
 def plan(self,text):
  ids=self.obj.encode_text(text);r=self.contract.plan(ids,expected_bytes=(' '+text.strip()).encode('utf-8'),expected_tokenizer_sha=self.contract.tokenizer_sha)
  self.assertEqual(r.original_ids(),tuple(ids));self.assertEqual(r.original_bytes(),(' '+text.strip()).encode());self.assertEqual(tuple(ids[i] for i in r.selected_positions),r.selected_ids)
  self.assertEqual([p.start for p in r.pieces[1:]],[p.end for p in r.pieces[:-1]])
  self.assertEqual(r.raw_sha,sha256(r.original_bytes()).hexdigest())
  return r
 def test_actual_collision_and_source_disjoint_compounds(self):
  pairs=(('held-3','held-11'),('rack_31','rack_32'),('unit-A','unit-B'),('v1.2','v1.3'),('slot/7','slot/8'),('port:9','port:8'),('site@x','site@y'),('w-α','w-β'),('сектор-3','сектор-4'),('患者-1','患者-2'))
  for a,b in pairs:
   x=self.plan('Report the measurement of source '+a+'.');y=self.plan('Report the measurement of source '+b+'.')
   self.assertNotEqual(x.selected_ids,y.selected_ids,(a,b));self.assertIn(a,[s.text for s in x.lexemes if s.retained]);self.assertIn(b,[s.text for s in y.lexemes if s.retained])
  a=self.obj.encode_text('Report the measurement of source held-3.');b=self.obj.encode_text('Report the measurement of source held-11.')
  self.assertEqual(self.obj.clause_content_ids(a),self.obj.clause_content_ids(b))
  self.assertEqual(self.plan('Report the measurement of source held-3.').selected_ids,(6358,15558,2723,2714,12,18))
 def test_numeric_signed_decimal_and_dates(self):
  for x,y in (('3','11'),('-3','3'),('+3','3'),('3.14','3.15'),('0.5','.5'),('1,000','1000'),('2026-01-01','2026-01-02'),('12:30','12:31'),('#7','#8')):
   a=self.plan('Quantity '+x+'.');b=self.plan('Quantity '+y+'.');self.assertNotEqual(a.selected_ids,b.selected_ids,(x,y));self.assertIn(x,[s.text for s in a.lexemes if s.retained])
 def test_unicode_split_and_exact_no_normalization(self):
  # Reversible split Unicode BPE across individual byte tokens (actual IDs).
  text='Жёлтый-2';ids=tuple(t._WORKER_VOCAB[t._GPT2_BYTE_ENCODER[b]] for b in text.encode('utf-8'))
  r=self.contract.plan(ids,expected_bytes=text.encode());self.assertEqual(r.selected_ids,ids);self.assertEqual(r.original_bytes(),text.encode());self.assertEqual(r.selected_bytes().decode(),text)
  a=self.plan('Café-2');b=self.plan('Cafe\u0301-2');self.assertNotEqual(a.selected_ids,b.selected_ids);self.assertNotEqual(a.raw_sha,b.raw_sha)
 def test_ordinary_stopwords_and_punctuation(self):
  for txt in ('Report the measurement of source.','Hello, world!','the cat and the dog.','the, a, an!'):
   r=self.plan(txt);ids=self.obj.encode_text(txt);self.assertEqual(r.selected_ids,tuple(self.obj.clause_content_ids(ids)),txt)
  r=self.plan('the;3, cat.');self.assertEqual([s.text for s in r.lexemes if s.retained],['3','cat'])
  self.assertEqual(self.plan('!!!').selected_ids,())
  self.assertEqual(self.plan('source 3.').selected_bytes(),b' source 3')
 def test_strict_malformed_and_ambiguous(self):
  byteid=lambda b:t._WORKER_VOCAB[t._GPT2_BYTE_ENCODER[b]]
  for ids in ((byteid(0xff),),(byteid(0xc3),),(50256,),(-1,),(True,),(9999999,)):
   with self.assertRaises(ValueError):self.contract.plan(ids)
  with self.assertRaises(ValueError):self.plan('\u0301bad')
  with self.assertRaises(ValueError):self.plan('foo\u202ebar')
  ids=self.obj.encode_text('source 7');
  with self.assertRaises(ValueError):self.contract.plan(ids,expected_bytes=b' source 8')
  with self.assertRaises(ValueError):self.contract.plan(ids,expected_tokenizer_sha='0'*64)
  # Deliberately malformed custom raw token crosses two lexical units or a
  # lexical unit and a punctuation boundary; cannot split a token ID.
  for raw in ('cat,','cat dog'):
   enc=''.join(t._GPT2_BYTE_ENCODER[b] for b in raw.encode());m={0:enc};pin=tokenizer_digest(m,t._GPT2_BYTE_DECODER)
   with self.assertRaises(ValueError):plan_spans((0,),m,t._GPT2_BYTE_DECODER,Flat.CONTENT_STOP,tokenizer_sha=pin,special_ids=())
 def test_immutable_version_and_determinism(self):
  r=self.plan('descriptor A-1');self.assertEqual(r,self.plan('descriptor A-1'));self.assertEqual(r.policy_sha,self.contract.policy_sha)
  self.assertNotEqual(policy_digest(Flat.CONTENT_STOP|{'descriptor'}),r.policy_sha)
  with self.assertRaises(AttributeError):self.contract.tokenizer_sha='bad'
  with self.assertRaises(TypeError):self.contract._raw[1]='bad'
  m=dict(self.obj.inv);m[0],m[1]=m[1],m[0];self.assertNotEqual(tokenizer_digest(m,t._GPT2_BYTE_DECODER,asset_sha=self.assets),self.contract.tokenizer_sha)

if __name__=='__main__':unittest.main()
