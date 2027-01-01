import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y575.run import witnesses,retain,full_margin,batch_margin,counted_observe,changed_mask
class Tests(unittest.TestCase):
 def test_old_failure_retains_all_attempts(self):
  W=torch.zeros((4,50257),dtype=torch.float32)
  for i,t in enumerate((9,7,8,50256)):W[i,t]=1
  core=SimpleNamespace(spiking_language_loop=SimpleNamespace(w_projector=W),eos_token_id=50256,encode_text=lambda x:[7,8])
  rows=[]
  for cid,positions in [('A',[0]),('B',[1,2,3])]:
   for j,i in enumerate(positions):
    x=torch.eye(4)[i];s=x@W;y=int(s.argmax());rows.append(dict(id=cid,position=j,x=packed(x),event=True,native_eventful=True,winner=y,selected=y,scores_sha=data_sha256(s)))
  r=dict(rows=rows,report=dict(rows=[dict(case_id='A',completed_correct=False,learned_eos=False),dict(case_id='B',completed_correct=True,learned_eos=True)]))
  cases=[dict(id=k,phase='A',answer='two') for k in ('A','B')];obs,ok,stats=witnesses(core,r,cases,old_only=True)
  self.assertFalse(ok);self.assertEqual(obs,[]);self.assertEqual(len(stats),2);self.assertTrue(stats[1]['completed'])
 def test_full_accumulated_margin(self):
  W=torch.zeros((2,50257));W[0,7]=1;W[1,8]=.5
  rows=[dict(id='x',position=i,x=packed(torch.eye(2)[i]),target=y) for i,y in enumerate((7,8))]
  ledger={};retain(ledger,rows);retain(ledger,rows);self.assertEqual(len(ledger),2);self.assertEqual(full_margin(W,list(ledger.values())),.5);self.assertEqual(batch_margin(W,list(ledger.values())),.5)
 def test_actual_changed_column_mask_not_touched_keys(self):
  A=torch.zeros((2,3));C=A.clone();S=A.clone();C[:,0]=1;S[:,0]=1;S[:,1]=1
  self.assertFalse(torch.equal(changed_mask(A,C),changed_mask(A,S)));S[:,1]=0;self.assertTrue(torch.equal(changed_mask(A,C),changed_mask(A,S)))
 def test_counter_complete_and_partial(self):
  core=SimpleNamespace(chemistry=SimpleNamespace(tick=0),moe_cortex=SimpleNamespace(global_clock_tick=0),life=SimpleNamespace())
  def tick():core.chemistry.tick+=1;core.moe_cortex.global_clock_tick+=1
  core.life.tick=tick;core.pure_neural_generate_response=lambda:core.life.tick()
  def fake(core,cases,fit,receipts):
   for c in cases:core.pure_neural_generate_response()
   return dict(report=dict(physical_ticks=len(cases),rows=cases))
  with patch('experiments.knowledge_core_unification.yellow.y575.run.observe',fake):
   l=dict(ticks=0,actual_attempts=0,report_complete=False);counted_observe(core,[1,2],True,[],l);self.assertEqual(l,dict(ticks=2,actual_attempts=2,report_complete=True))
  def partial(core,cases,fit,receipts):
   core.pure_neural_generate_response();raise ValueError('actual failure')
  with patch('experiments.knowledge_core_unification.yellow.y575.run.observe',partial):
   l=dict(ticks=0,actual_attempts=0,report_complete=False)
   with self.assertRaises(ValueError):counted_observe(core,[1,2],True,[],l)
   self.assertEqual(l,dict(ticks=1,actual_attempts=1,report_complete=False))
if __name__=='__main__':unittest.main()
