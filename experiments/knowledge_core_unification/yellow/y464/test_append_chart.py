import unittest
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
from dataclasses import replace
import os
import numpy as np
import torch
from ziwago.app import tokenizer as t
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.core.sdr import CompositionalVSABPEEncoder
from experiments.knowledge_core_unification.yellow.y452.lexical_spans import LexicalTokenizer
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,record,paired
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory
if __package__:
 from .append_chart import Partition,start,append,requalify,transmit,lexical_seed,encoder_pin
else:
 from append_chart import Partition,start,append,requalify,transmit,lexical_seed,encoder_pin

ASSETS=Path(os.environ.get('Y464_ASSETS','/workspace/scratch/b29c63c93a9b/lane1beta-yellow'))

class TokenCore:
 CONTENT_STOP=Flat.CONTENT_STOP
 encode_text=Flat.encode_text


def key(name,place=HOME,predicate='sense'):return (*place,predicate,'agent',name,'patient')

class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(1);vp=ASSETS/'data/gpt2/vocab.json';mp=ASSETS/'data/gpt2/merges.txt';t._init_bpe_worker(str(vp),str(mp));v,_,_=t._worker_bpe_state()
  cls.core=TokenCore();cls.core.vsa_encoder=CompositionalVSABPEEncoder(str(vp),str(mp),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=46401)
  cls.lex=LexicalTokenizer({i:s for s,i in v.items()},t._GPT2_BYTE_DECODER,Flat.CONTENT_STOP,asset_sha=(sha256(vp.read_bytes()).hexdigest(),sha256(mp.read_bytes()).hexdigest()))
 def setUp(self):
  self.w=world(46401,12,reserved=('future-77',));self.m=Memory.acquire(self.w.body,('sense',),seed=46401);self.names=sorted(self.w.states);self.c=start(self.core,self.lex,self.m)
  self.pole=np.random.default_rng(42).normal(size=64).astype('f4') # fixed offline context test, not native trajectory
 def test_append_refresh_actual_reserved_then_observed(self):
  c=append(self.c,self.core,self.lex,self.m,key(self.names[0]));c=append(c,self.core,self.lex,self.m,key(self.names[1]));old_codes=tuple((e.latent,e.code64) for e in c.entries);p_before=c.partition.project_context(self.pole).tobytes();enc_before=encoder_pin(self.core)
  old_cues=[transmit(c,self.core,self.lex,self.m,'Read source '+name,key(name),self.pole)[0].tobytes() for name in self.names[:2]]
  with self.assertRaises(ValueError):append(c,self.core,self.lex,self.m,key('future-77'))
  with self.assertRaises(ValueError):append(c,self.core,self.lex,self.m,key('not-observed'))
  record(self.w.body,'actual-future','future-77',{8:(1.,0.,0.),17:(0.,1.,0.)});self.assertFalse(self.m.current());m2=self.m.refresh();self.assertNotEqual(c.generation,m2.generation)
  with self.assertRaises(ValueError):transmit(c,self.core,self.lex,m2,'Read source '+self.names[0],key(self.names[0]),self.pole)
  c2=append(c,self.core,self.lex,m2,key('future-77'));self.assertEqual(tuple((e.latent,e.code64) for e in c2.entries[:2]),old_codes);self.assertEqual(c2.partition.project_context(self.pole).tobytes(),p_before);self.assertNotEqual(c.map_sha,c2.map_sha)
  self.assertEqual([transmit(c2,self.core,self.lex,m2,'Read source '+name,key(name),self.pole)[0].tobytes() for name in self.names[:2]],old_cues)
  self.assertEqual(encoder_pin(self.core),enc_before);y,r=transmit(c2,self.core,self.lex,m2,'Read source future-77',key('future-77'),self.pole);self.assertEqual(r['address'],key('future-77'));self.assertFalse(np.array_equal(y,np.frombuffer(old_cues[0],dtype='f4')))
  with self.assertRaises(ValueError):transmit(c2,self.core,self.lex,m2,'Read source future-77 and '+self.names[0],key('future-77'),self.pole)
  with self.assertRaises(ValueError):transmit(c2,self.core,self.lex,m2,'Read source no-such-source',key('future-77'),self.pole)
  with self.assertRaises(ValueError):transmit(c2,self.core,self.lex,m2,'Read source future-77',key(self.names[0]),self.pole)
 def test_actual_revocation_and_revision_refused(self):
  name=self.names[0];c=append(self.c,self.core,self.lex,self.m,key(name));pin=c.entries[0].qualified.pins[0];self.w.body.revoke(pin);m2=self.m.refresh()
  with self.assertRaises(ValueError):requalify(c,self.core,self.lex,m2)
  with self.assertRaises(ValueError):append(c,self.core,self.lex,m2,key(self.names[1]))
  # Explicit same-value revision changes factual lineage, still refuses old chart.
  w=world(46401,12);m=Memory.acquire(w.body,('sense',),seed=46401);c=start(self.core,self.lex,m);c=append(c,self.core,self.lex,m,key(name));record(w.body,'obs-'+name,name,w.states[name],revision=1);m2=m.refresh()
  with self.assertRaises(ValueError):requalify(c,self.core,self.lex,m2)
 def test_same_source_typed_context_predicate_distinct(self):
  body=KnowledgeBody('typed-chart',['source-9','sensor'],{'sense':('agent','patient'),'measure':('agent','patient')})
  places=(HOME,('lab','south',7),HOME);preds=('sense','sense','measure');keys=[]
  for i,(place,pred) in enumerate(zip(places,preds)):
   for group in ('red','blue'):body.write(paired('typed-'+str(i),group,'fit','source-9',pred,'sensor',{}, {8:(1.,0.,0.),17:(0.,1.,0.)},place=place))
   keys.append(key('source-9',place,pred))
  m=Memory.acquire(body,('sense','measure'),seed=46403);c=start(self.core,self.lex,m)
  for k in keys:c=append(c,self.core,self.lex,m,k)
  self.assertEqual(len({e.lexical_sha for e in c.entries}),3)
  outputs=[transmit(c,self.core,self.lex,m,'Read source-9',k,self.pole)[0] for k in keys]
  self.assertEqual(len({x.tobytes() for x in outputs}),3)
  for x in outputs:self.assertAlmostEqual(np.linalg.norm(x),1.,places=6)
  for i in range(3):
   for j in range(i):self.assertAlmostEqual(float(np.linalg.norm(outputs[i]-outputs[j])),1.,places=6) # alpha=sqrt(.5), same context, orthogonal source code
  with self.assertRaises(ValueError):transmit(c,self.core,self.lex,m,'Read source-9',key('source-9',('lab','east',7)),self.pole)
 def test_capacity_rank_stale_clone_and_corruption(self):
  c=start(self.core,self.lex,self.m,partition=Partition(2,46401));c=append(c,self.core,self.lex,self.m,key(self.names[0]));c=append(c,self.core,self.lex,self.m,key(self.names[1]))
  with self.assertRaises(ValueError):append(c,self.core,self.lex,self.m,key(self.names[2]))
  c=start(self.core,self.lex,self.m);c=append(c,self.core,self.lex,self.m,key(self.names[0]));raw,toks,sha=lexical_seed(self.core,self.lex,key(self.names[0]))
  mod=append.__module__
  with patch(mod+'.lexical_seed',return_value=(raw,toks,sha)):
   with self.assertRaises(ValueError):append(c,self.core,self.lex,self.m,key(self.names[1]))
  w=world(46401,12,reserved=('future-77',));m=Memory.acquire(w.body,('sense',),seed=46401);self.assertEqual(m.generation,self.m.generation)
  with self.assertRaises(ValueError):requalify(c,self.core,self.lex,m)
  with self.assertRaises(ValueError):requalify(replace(c,map_sha='bad'),self.core,self.lex,self.m)
 def test_fixed_context_exact_orthogonal(self):
  p=Partition();B=p.basis;self.assertTrue(np.array_equal(B.T@B,np.eye(64)));self.assertTrue(np.array_equal(p.source.T@p.context,np.zeros((32,32))))
  c=append(self.c,self.core,self.lex,self.m,key(self.names[0]));v=c.entries[0].vector();self.assertAlmostEqual(np.linalg.norm(v),1.);np.testing.assert_allclose(p.context.T@v,0.,atol=1e-14)
  with self.assertRaises(ValueError):transmit(c,self.core,self.lex,self.m,'Read '+self.names[0],key(self.names[0]),v)
if __name__=='__main__':unittest.main()
