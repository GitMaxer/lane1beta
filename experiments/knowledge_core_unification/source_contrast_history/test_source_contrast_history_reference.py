"""Detached exact registry/source and causal history boundary controls."""
import copy,concurrent.futures,unittest
import torch
from pilot_scope import LiteralOccurrence,Registry
from source_contrast_history_reference import SourceHistory,CompletedWriter,digest,DIM,DOSE
class Owner:pass
def receipt(reg,sid,cue,context,role="giver",wrapper=0):
 raw=(f"At {context}, cue {cue}." if wrapper==0 else f"{cue} in {context}.").encode()
 out=[]
 for label,lit,cls in ((role,cue,"person"),("context",context,"place")):
  b=lit.encode();i=raw.index(b);r=LiteralOccurrence("source-scope",sid,0,sid+":"+label,raw,i,i+len(b),label,cls,lit);reg.add(r);out.append(r)
 return tuple(out)
def feature(*coords):
 x=torch.zeros(DIM);x[:len(coords)]=torch.tensor(coords,dtype=torch.float32);return x
class HistoryTests(unittest.TestCase):
 def setUp(self):
  self.o=Owner();self.reg=Registry()
  self.q={"n":receipt(self.reg,"n","Mia","north archive"),"e":receipt(self.reg,"e","Mia","east archive"),
   "n2":receipt(self.reg,"n2","Mia","north archive",wrapper=1),"e2":receipt(self.reg,"e2","Mia","east archive",wrapper=1),
   "wrong":receipt(self.reg,"wrong","Ada","east archive"),"role":receipt(self.reg,"role","Mia","east archive","receiver")}
  self.h=SourceHistory(self.o,self.reg,7,capacity=4,max_events=16)
 def begin(self,sid,t,x,event=None,**kw):
  return self.h.begin(self.o,7,*self.q[sid],x,(t,t+1),event or f"event-{t}",eventful=kw.get("eventful",True),position=kw.get("position",0))
 def commit(self,r):
  self.h.commit(self.o,7,r,CompletedWriter(r.event_ref,7,r.tick,r.feature_sha256))
 def test_cold_same_context_and_contrast_sham(self):
  a=self.begin("n",1,feature(1,0,1));self.assertIsNone(self.h.propose(self.o,7,a));self.commit(a)
  b=self.begin("n2",3,feature(1,0,2));self.assertIsNone(self.h.propose(self.o,7,b));self.commit(b)
  c=self.begin("e",5,feature(1,1,1));p=self.h.propose(self.o,7,c);s=self.h.propose(self.o,7,c,"sham")
  self.assertIsNotNone(p);self.assertIsNotNone(s);self.assertIsNone(self.h.propose(self.o,7,c,"same_context"))
  self.assertEqual(p.prior_event,b.event_ref);self.assertEqual(p.dose,s.dose);self.assertEqual(p.dose,DOSE)
  u=torch.nn.functional.normalize(c.feature,dim=0)
  for q in (p,s):
   self.assertAlmostEqual(float(q.direction.norm()),1,places=6);self.assertAlmostEqual(float(q.direction@u),0,places=6);self.assertTrue(self.h.valid(self.o,7,c,q));self.assertFalse(q.authority or q.execution_permitted)
  self.assertFalse(torch.equal(p.direction,s.direction));self.assertIs(self.h.propose(self.o,7,c),p)
  self.commit(c);self.assertFalse(self.h.valid(self.o,7,c,p))
  d=self.begin("n",7,feature(2,0,1));self.assertIsNotNone(self.h.propose(self.o,7,d));self.assertIsNotNone(self.h.propose(self.o,7,d,"same_context"));self.commit(d)
 def test_other_identity_and_role_never_prior(self):
  a=self.begin("wrong",1,feature(1,1));self.commit(a)
  b=self.begin("role",3,feature(1,2));self.commit(b)
  c=self.begin("n",5,feature(1,3));self.assertIsNone(self.h.propose(self.o,7,c));self.commit(c)
 def test_epoch_revocation_and_foreign(self):
  a=self.begin("n",1,feature(1,0,1));self.commit(a);b=self.begin("e",3,feature(1,1,1));p=self.h.propose(self.o,7,b);self.assertTrue(self.h.valid(self.o,7,b,p))
  self.assertFalse(self.h.valid(Owner(),7,b,p));self.assertFalse(self.h.valid(self.o,8,b,p))
  with concurrent.futures.ThreadPoolExecutor(1)as ex:self.assertFalse(ex.submit(self.h.valid,self.o,7,b,p).result())
  self.reg.revoke(self.q["n"][0].occurrence_id);self.assertFalse(self.h.valid(self.o,7,b,p))
  with self.assertRaises(ValueError):self.h.propose(self.o,7,b)
  self.h.close()
 def test_bad_commit_duplicate_and_abort(self):
  a=self.begin("n",1,feature(1,0,1))
  with self.assertRaises(ValueError):self.h.commit(self.o,7,a,CompletedWriter(a.event_ref,7,a.tick,"wrong"))
  with self.assertRaises(ValueError):self.h.commit(self.o,7,a,CompletedWriter(a.event_ref,True,a.tick,a.feature_sha256))
  self.h.abort(self.o,7,a);self.assertEqual(self.h.counts()["committed"],0)
  with self.assertRaises(ValueError):self.begin("n",3,feature(1,0,1),event=a.event_ref)
  with self.assertRaises(ValueError):self.begin("n",1,feature(1,0,1))
  with self.assertRaises(ValueError):self.begin("n",3,feature(1,0,1),eventful=False)
  with self.assertRaises(ValueError):self.begin("n",3,feature(1,0,1),position=1)
  b=self.begin("n",3,feature(1,0,1));self.commit(b)
 def test_mutation_copy_and_mismatched_source(self):
  a=self.begin("n",1,feature(1,0,1));self.commit(a);b=self.begin("e",3,feature(1,1,1));p=self.h.propose(self.o,7,b)
  self.assertFalse(self.h.valid(self.o,7,b,copy.copy(p)));self.assertIsNone(self.h.propose(self.o,7,copy.copy(b)))
  p.direction[0]+=1;self.assertFalse(self.h.valid(self.o,7,b,p));self.h.abort(self.o,7,b)
  with self.assertRaises(ValueError):self.h.begin(self.o,7,self.q["n"][0],self.q["e"][1],feature(1,1),(5,6),"bad",eventful=True,position=0)
 def test_fifo_and_degenerate(self):
  self.h.close();self.h=SourceHistory(self.o,self.reg,7,capacity=2,max_events=16)
  a=self.begin("e",1,feature(1,0));self.commit(a)
  b=self.begin("n",3,feature(1,0));self.assertIsNone(self.h.propose(self.o,7,b));self.commit(b)
  c=self.begin("n2",5,feature(1,1));self.commit(c)
  d=self.begin("n",7,feature(1,2));self.assertIsNone(self.h.propose(self.o,7,d));self.assertEqual(self.h.counts()["committed"],2);self.commit(d)
  self.h.close();self.assertFalse(self.h.valid(self.o,7,d,None))
if __name__=="__main__":unittest.main()
