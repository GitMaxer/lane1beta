import unittest
from types import SimpleNamespace
import numpy as np
from sourcepair34 import *
from pair34 import *
from model32 import encode_field
from source32 import uniform
from bench29 import theta
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from path31 import BridgePublic,graph_bridge,Direct
from experiments.knowledge_core_unification.hkb.body import _receipt
class Tests(unittest.TestCase):
 def numeric_cal(self):
  return SimpleNamespace(policy=dict(pair_table={'sparse':{f'{i}-{j}':dict(threshold=.005) for i in range(3) for j in range(3) if i!=j}}))
 def preds(self):
  f=uniform();y=encode_field(f);masks=((0,1,2,3,4,5),(0,1,2,3,6,7),(0,1,4,5,6,7));ps=[]
  for mask in masks:
   p=np.full((8,3),np.nan);p[list(mask)]=y[list(mask)];ps.append(p)
  return f,ps
 def test_pairwise_support_without_global_intersection(self):
  f,ps=self.preds();ps[1][[2,3],0]+=.5;ps[2][[4,5],0]+=.5;cal=self.numeric_cal()
  self.assertIsNone(residuals(tuple(ps),f,f)['costs']);a=compare(cal,'sparse',0,1,ps[0],ps[1],f,f);b=compare(cal,'sparse',0,2,ps[0],ps[2],f,f);self.assertEqual((a['winner'],b['winner']),(0,0));self.assertEqual(len(a['residual']['common']),4);self.assertEqual(len(b['residual']['common']),4)
 def test_nontransitive_direct_evidence_refuses_global_order(self):
  f,ps=self.preds();ps[1][[2,3],0]+=.5;ps[0][[4,5],0]+=.5;ps[2][[6,7],0]+=.5;cal=self.numeric_cal();wins=[set() for _ in ps]
  for i,j in ((0,1),(0,2),(1,2)):
   r=compare(cal,'sparse',i,j,ps[i],ps[j],f,f);self.assertEqual(r['status'],'direct_winner')
   if r['winner']==0:wins[i].add(j)
   else:wins[j].add(i)
  self.assertEqual(wins,[{1},{2},{0}]);self.assertFalse(any(len(x)==2 for x in wins))
 def test_same_type_has_no_pairwise_permission(self):
  f,ps=self.preds();r=compare(self.numeric_cal(),'sparse',0,0,ps[0],ps[0],f,f);self.assertEqual(r['status'],'insufficient_pair_support');self.assertIsNone(r['winner'])
 def test_actual_balanced_three_context_current_proof_and_weak_scope(self):
  w=build(80731);a=CarrierAdapter(w,theta());bp=BridgePublic(FactorPublic(a));path=triple_path(w);cue=TransferCue(path,w['s1'],w['panel'][0]['measurement']);p=prepare_transfer(bp,cue);self.assertEqual(p['status'],'current');self.assertEqual((p['path_result']['status'],p['path_result']['count'],len(p['keys'])),('ambiguous_paths',3,3))
  f=CarrierAdapter(w,theta());ib=BridgePublic(FactorPublic(f));flat=(f.A[:,None,:]*f.O[None,:,:]).reshape(-1,f.access_width).astype(np.int8);g=graph_bridge(f,ib.index,path,flat,Direct(f).route);q=prepare_transfer(ib,cue,g);self.assertEqual(p['path'],q['path']);self.assertEqual(p['keys'],q['keys'])
  pin,row=live(w,'bridge-exemplar-0')[0];self.assertEqual(w['body'].write((Revoke(_receipt(pin)),)).status,'source_and_memory_current');self.assertEqual(bp.sync_after_external()['status'],'current');self.assertEqual(prepare_transfer(bp,cue)['status'],'source_path_not_ambiguous')
if __name__=='__main__':unittest.main()
