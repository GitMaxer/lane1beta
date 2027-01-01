import unittest,copy
from types import SimpleNamespace
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from position_bound_votes import projection
class PositionVotes(unittest.TestCase):
 def test_native_full_ancestry_and_offset_exact(self):
    for seed in(5,9):
     d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=seed);d.episodic.vsa_dht.next_ep_id=17
     q=torch.arange(1,65,dtype=torch.float);ec=torch.ones(1,32);dg=torch.zeros(1,96)
     for i,targets in enumerate(([7,3,7,50256],[7,4,50256],[7,3,5,50256])):
      self.assertTrue(d.store_episode(ec,dg,q[None],.1,.1,language_payload={'query':q,'target_ids':targets,'key':str(i)}))
     rows={r[5]['dht_episode_id']:r[5]for r in d.episodic.episodes};root=data_sha256(export_runtime_tree(d));rec=SimpleNamespace(recalled_episode_ids=[17,18,19],recall_scores=[.6,1.,1.],predicted_next=q)
     for prefix,want in [((),{7}),((7,),{3,4}),((7,3),{7,5,50256}),((7,3,7),{50256}),((99,),{3,4})]:
      votes,status,diag=d.language_evidence(rec,q,prefix,return_diagnostics=True,capture_vote_ancestry=True)
      narrowed,ancestry=projection(votes,diag,prefix,rows);self.assertEqual(set(narrowed),want);self.assertTrue(all(narrowed[t]<=votes[t]for t in narrowed));self.assertEqual(set(narrowed),set(ancestry))
      bad=copy.deepcopy(diag);bad['vote_winning_episode_ids']={}
      with self.assertRaises((ValueError,RuntimeError)):projection(votes,bad,prefix,rows)
      bad=copy.deepcopy(rows);bad.pop(19,None)
      with self.assertRaises((ValueError,RuntimeError)):projection(votes,diag,prefix,bad)
     self.assertEqual(root,data_sha256(export_runtime_tree(d)))
 def test_no_recall(self):
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=3);v,s,r=d.language_evidence(None,torch.ones(64),[],return_diagnostics=True,capture_vote_ancestry=True);self.assertEqual(projection(v,r,[],{}),({},{}))
class PositionScope(unittest.TestCase):
 def test_actual_native_vote_scope_shadow_and_guard(self):
    from unittest.mock import patch
    from native_position_vote_scope import PositionVoteScope
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=5);d.episodic.vsa_dht.next_ep_id=17
    q=torch.arange(1,65,dtype=torch.float);ec=torch.ones(1,32);dg=torch.zeros(1,96)
    self.assertTrue(d.store_episode(ec,dg,q[None],.1,.1,language_payload={'query':q,'target_ids':[7,50256],'key':'actual'}))
    rec=SimpleNamespace(recalled_episode_ids=[17],recall_scores=[1.],predicted_next=q)
    payloads={17:d.episodic.episodes[0][5]};core=SimpleNamespace(life=SimpleNamespace(hippo=d),chemistry=SimpleNamespace(tick=12))
    proof={'source_id':'source'};adapter=SimpleNamespace(mode='bound',core=core,bridge=SimpleNamespace(active=SimpleNamespace(source_id='source')),witnesses=[dict(episode_id=17)],current=lambda:proof,last_recall={d.tick_n:[dict(source='source',returned=[17])]})
    reference=d.language_evidence(rec,q,[],return_diagnostics=True)
    root=data_sha256(export_runtime_tree(d));shadow=PositionVoteScope(adapter,False)
    with patch.object(shadow,'exact_current_payloads',return_value=payloads),shadow.scope():
     self.assertEqual(d.language_evidence(rec,q,[],return_diagnostics=True),reference)
    self.assertEqual(shadow.rows[0]['status'],'qualified_shadow')
    active=PositionVoteScope(adapter,True)
    with patch.object(active,'exact_current_payloads',return_value=payloads),active.scope():
     v,_,r=d.language_evidence(rec,q,[],return_diagnostics=True);self.assertEqual(set(v),{7});self.assertEqual(r['positive_vote_count'],1)
     v,_,_=d.language_evidence(rec,q,[7],return_diagnostics=True);self.assertEqual(set(v),{50256})
     adapter.last_recall={}
     self.assertEqual(d.language_evidence(rec,q,[],return_diagnostics=True),reference)
     adapter.current=lambda:None
     self.assertEqual(d.language_evidence(rec,q,[],return_diagnostics=True),reference)
    self.assertEqual([x['status']for x in active.rows],['qualified_position_return','qualified_position_return','refused_projection','no_current_source'])
    self.assertEqual(root,data_sha256(export_runtime_tree(d)))
