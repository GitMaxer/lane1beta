import copy,unittest,math
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import pack,digest
from experiments.knowledge_core_unification.yellow.y571.calibrate import prepare,observe,predictions
from experiments.knowledge_core_unification.yellow.y576.adaptive import *
def fake(owner=1,j=0,z=2,k=(4,1),amps=(4,-1)):
 """Synthetic algebra only, not a native connector."""
 t=j+11;src=sorted(((z-1)%4,(z-2)%4));ws=[];es=[];os=[]
 for i,s in enumerate(src):
  w=np.ones((1,1,32,32),dtype=np.float32);idx=np.zeros((1,1),dtype=np.int64)
  ws.append(dict(edge=(s,z),indices=pack(idx),weights=pack(w),block=32,n_pre=32,n_post=32))
  e=np.zeros((1,32),dtype=np.float32);e[0,:k[i]]=1;ep=pack(e);es.append(ep)
  out=np.zeros_like(e);out[0,0]=amps[i];op=pack(out);os.append(dict(edge=(s,z),tick=[t,t],gain=1.,input=ep,raw=op,delivered=op))
 p=prepare(owner,digest([owner,j]),t,z,ws,es,digest([owner,j,'scope']))
 v=np.zeros((1,32),dtype=np.float32);v[0,0]=sum(amps)
 return p,observe(p,os,v)
def pair(owner=1,j=0,k=(4,1),amps=(4,-1)):
 rows=[fake(owner,j,z,k,amps) for z in (2,3)];return [p for p,o in rows],[o for p,o in rows]
def tick(c,owner,j,k=(4,1),amps=(4,-1)):
 p,o=pair(owner,j,k,amps);r=c.propose(p);a=c.advance(r,p,o);return r,a
class Tests(unittest.TestCase):
 def test_predict_before_label_and_bounded_update(self):
  c=Controller(1,Config(.60,1.));p,o=pair();r=c.propose(p);p2,o2=pair(amps=(1,-4));self.assertEqual(r,c.propose(p2));self.assertEqual(c.learned_sha,r['before_learned_sha'])
  a=c.advance(r,p,o);self.assertEqual(sum(u['status']=='updated' for u in a['updates']),2);self.assertAlmostEqual(c.state[2].delta,.3);self.assertTrue(all(abs(s.delta)<=BOUND for s in c.state.values()))
  p,o=pair(j=1);r=c.propose(p);self.assertGreater(r['predictions'][0]['p'][0],predictions(p[0],1.,'frob')[0])
 def test_no_label_invariant_and_gap_retention(self):
  c=Controller(1,Config(.60,.90));tick(c,1,0);s=c.learned_sha;tick(c,1,1,k=(4,0),amps=(1,0));self.assertEqual(c.learned_sha,s);self.assertEqual(c.state[2].last,11)
  p,o=pair(j=2);r=c.propose(p);self.assertAlmostEqual(r['predictions'][0]['effective_delta'],.27)
 def test_control_no_same_tick_or_future(self):
  for mode in ('lag','shuffle'):
   c=Controller(1,Config(.60,1.,mode));r,a=tick(c,1,0);self.assertEqual([u['status'] for u in a['updates']],['prior_control_unavailable']*2);self.assertFalse(c.state)
   r,a=tick(c,1,1,amps=(1,-4));self.assertEqual([u['status'] for u in a['updates']],['updated']*2);self.assertTrue(all(s.delta>0 for s in c.state.values()))
 def test_label_scope_failure_atomic(self):
  c=Controller(1,Config(.15,1.));p,o=pair();r=c.propose(p);bad=copy.deepcopy(o);bad[1]['root']='a'*64;bad[1]['sha']=digest({k:v for k,v in bad[1].items() if k!='sha'})
  with self.assertRaises(ValueError):c.advance(r,p,bad)
  self.assertFalse(c.state);self.assertIsNone(c.last_tick);self.assertEqual(c.history,[])
 def test_stale_clock_or_structure_rejected(self):
  c=Controller(1,Config(.15,1.));tick(c,1,0);p,o=pair(j=2)
  with self.assertRaises(ValueError):c.propose(p)
  p,o=pair(j=1);p[0]['edges'][0]['structural_sha']='f'*64;p[0]['sha']=digest({k:v for k,v in p[0].items() if k!='sha'})
  with self.assertRaises(ValueError):c.propose(p)
 def test_no_update_exact_frozen_and_cal_seal(self):
  owners={i:[r for j in range(3) for r in [fake(i,j,z) for z in (2,3)]] for i in (1,2)}
  seal=seal_cal(owners);self.assertEqual(len(seal['grid']),12);r=controls(owners,seal);self.assertEqual(r['no_update']['owner_balanced'],r['no_update']['baseline']['frob']);self.assertEqual(r['no_update']['updates'],0);self.assertEqual(r['genuine']['updates'],12)
 def test_current_receipt_mutation_refusal(self):
  c=Controller(1,Config(.15,1.));p,o=pair();r=c.propose(p);r['predictions'][0]['p']=[1,Q-1];r['sha']=digest({k:v for k,v in r.items() if k!='sha'})
  with self.assertRaises(ValueError):c.advance(r,p,o)
if __name__=='__main__':unittest.main()
