import math,unittest,torch
from test_shared_reused import fixture,event,candidate_callback
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256
from live_contrast import LiveScope
from source_history import History
from credit import sha
import source_panel as sp
def sources():
 return [x for x in sp.sources('A')if x.split=='train'and x.source_id in ('A-train-0-0-sender-0','A-train-0-0-recipient-0')]
class Tests(unittest.TestCase):
 def test_history_causality_and_sham(self):
  loop=object();ss=sources();a,b=[x.source_id for x in ss];x=torch.zeros(516);x[0]=1;y=torch.zeros(516);y[0]=.8;y[1]=.6
  hs=[]
  for arm in ('stock','contrast','sham'):
   h=History(loop,ss);_,r=h.propose(loop,'wave1-0-'+a,'ONSET',(1,),x,arm);self.assertEqual(r['status'],'unpaired')
   h.commit(loop,'wave1-0-'+a,'ONSET',sha(x),'a'*64)
   z,r=h.propose(loop,'wave1-1-'+b,'ONSET',(2,),y,arm);self.assertEqual(r['status'],'qualified');self.assertEqual(r['prior_source'],a);self.assertAlmostEqual(float(z.norm()),float(y.norm()),places=6)
   h.commit(loop,'wave1-1-'+b,'ONSET',sha(y),'b'*64);hs.append(z)
  self.assertTrue(torch.equal(hs[0],y));self.assertGreater(float(torch.dot(hs[0],hs[1])),.98);self.assertAlmostEqual(float(torch.dot(hs[0],hs[1])),float(torch.dot(hs[0],hs[2])),places=6);self.assertFalse(torch.equal(hs[1],hs[2]))
 def test_actual_native_first_event(self):
  states=[];ss=sources();a,b=[x.source_id for x in ss]
  for arm in ('stock','contrast','sham'):
   m,_,_=fixture();l=SpikingLanguageLoop(m,seed=20,learning_rate=.1);l.ensure_tokens([0,1,2]);h=History(l,ss)
   # Isolated fixture only: one synthetic earlier read used to exercise actual
   # subsequent native writer; full run commits prior real writer only.
   x=torch.zeros(516);x[0]=1;h.propose(l,'wave0-0-'+a,'ONSET',(0,),x,arm);h.commit(l,'wave0-0-'+a,'ONSET',sha(x),'0'*64)
   out=event(m);records=[]
   with LiveScope(l,arm,records.append,h)as scope:
    with scope.teacher(out,0,0,'wave1-0-'+b,1.):
     with self.assertRaises(RuntimeError):candidate_callback(scope,l)
     z=l.learn(out,0,[0,1,2],1.);scope.result(z)
   r=records[0];self.assertTrue(r['scored']);self.assertEqual(r['history']['status'],'qualified');self.assertAlmostEqual(r['read_norm'],r['update_read_norm'],places=6)
   states.append((data_sha256(m.export_state_dict()),data_sha256((l.mesh_vector_encoder,l.temporal_encoder))))
  self.assertEqual(len(set(states)),1)
if __name__=='__main__':unittest.main(verbosity=2)
