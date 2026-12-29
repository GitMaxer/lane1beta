import unittest
import numpy as np
import torch
from knowledge_core import KnowledgeCore,Evidence
from experiment_core import row,c
from pole_witness import PoleLedger,binding
from writer import Bank,SourceSpan,apply,ReadoutBanks
class Tests(unittest.TestCase):
 def setUp(self):
  self.core=KnowledgeCore();self.q=np.eye(64,dtype=np.float32)[0];self.src=[]
  for i,k in enumerate(('s1','s2','at','a','b')):self.core.add_anchor(k,np.eye(64)[i]);
  self.make('first','s1','a','alpha');self.make('other','s2','b','omega')
 def make(self,name,subject,identity,text):
  row(self.core,'scope',name,(subject,'at',identity),self.src);cues=(c(self.core,'scope','agent',subject,name),c(self.core,'scope','attribute','at',name));answer=self.core.query('scope',cues,'object');refs=dict(answer.proof)[name];r=refs[0];raw=('prefix '+text+' suffix').encode();start=raw.index(text.encode());span=SourceSpan('scope',name,r[3],r[0],raw,text,start,start+len(text.encode()));setattr(self,name,(cues,span))
 def call(self,b,l,name,**kw):
  cues,sp=getattr(self,name);return apply(b,l,self.core,'scope',cues,'object',self.q,sp,**kw)
 def test_actual_writer_cross_identity_and_paraphrase(self):
  b=Bank();l=PoleLedger(3);b1,l1,d=self.call(b,l,'first');self.assertEqual(d.status,'APPEND_CANDIDATE');stock=b1.clone();i=ReadoutBanks._imprint_ca3_pole(stock,torch.from_numpy(self.q),list(b'omega'),[],1.);self.assertEqual(i,0);self.assertEqual(len(stock.w_ca3_attractors),1);self.assertFalse(torch.equal(stock.w_ca3_sdr[0],b1.w_ca3_sdr[0]));b2,l2,d=self.call(b1,l1,'other');self.assertEqual(d.status,'APPEND_CANDIDATE');self.assertEqual(len(b2.w_ca3_attractors),2);self.assertTrue(torch.equal(b2.w_ca3_sdr[0],b1.w_ca3_sdr[0]));self.assertTrue(torch.equal(b2.w_ca3_sdr[1],b2._compute_cortical_sdr2048(list(b'omega'),False)))
  self.make('para','s1','a','first-alpha');expected=b2.clone([0]);ReadoutBanks._imprint_ca3_pole(expected,torch.from_numpy(self.q),list(b'first-alpha'),[],2.);b3,l3,d=self.call(b2,l2,'para',f_mod=2.);self.assertEqual(d.status,'MERGE_CANDIDATE');self.assertIs(l3,l2);self.assertTrue(torch.equal(b3.w_ca3_sdr[0],expected.w_ca3_sdr[0]));self.assertTrue(torch.equal(b3.w_ca3_salience[0],expected.w_ca3_salience[0]));self.assertTrue(torch.equal(b3.sdr_column_usage,expected.sdr_column_usage));self.assertTrue(torch.equal(b3.w_ca3_sdr[1],b2.w_ca3_sdr[1]));self.assertEqual(len(b.w_ca3_attractors),0)
 def test_capacity_revocation_fault_rollback(self):
  b,l,d=self.call(Bank(),PoleLedger(1),'first');h=b.digest();z,m,d=self.call(b,l,'other');self.assertEqual(d.reason,'capacity_no_overwrite');self.assertIs(z,b);self.assertIs(m,l)
  self.make('para','s1','a','first-alpha');z,m,d=self.call(b,l,'para',inject_failure=True);self.assertEqual(d.status,'REFUSE');self.assertIs(z,b);self.assertEqual(b.digest(),h)
  r=self.core.witnesses.latest['scope','first','w0'];self.core.observe(Evidence('scope','revoke','first','w0',r.group,r.rev,'retract'));z,m,d=self.call(b,l,'para');self.assertEqual(d.reason,'capacity_no_overwrite');self.assertEqual(b.digest(),h)
 def test_source_span_conflict(self):
  b=Bank();l=PoleLedger();cues,sp=self.first
  from dataclasses import replace
  z,m,d=apply(b,l,self.core,'scope',cues,'object',self.q,replace(sp,literal='wrong'));self.assertEqual(d.status,'REFUSE');self.assertIs(z,b)
  row(self.core,'scope','amb',('s1','at','b'),self.src);z,m,d=self.call(b,l,'first');self.assertEqual(d.reason,'ambiguous');self.assertEqual(len(b.w_ca3_attractors),0)
if __name__=='__main__':unittest.main()
