import unittest
from types import SimpleNamespace
import torch
from native_memory_omission import QualifiedMemoryOmission
class Omission(unittest.TestCase):
 def test_direct_and_full_are_qualified_and_only_remove(self):
    core=SimpleNamespace(chemistry=SimpleNamespace(tick=17));proof={'source_id':'source'};a=SimpleNamespace(core=core,bridge=SimpleNamespace(active=object()),current=lambda:proof)
    row=dict(source='source',physical_tick=17,prefix=[],status='qualified_position_return');pos=SimpleNamespace(enabled=True,adapter=a,rows=[row])
    original_meta=dict(mesh_source_episode_ids=[4],cue_norm=1.,retrieval_status='original')
    original_vote={7:.4};q=torch.ones(64);core._episodic_mesh_context=lambda q,v:(torch.nn.functional.normalize(q,dim=0),original_meta)
    def vote(q,prefix):
        core._last_pool_c_meta=dict(mesh_source_episode_ids=[4],raw_candidates=1,status='actual')
        return original_vote,'actual'
    core._episodic_language_votes=vote
    direct=QualifiedMemoryOmission(pos,'direct')
    with direct.scope():
        cue,meta=core._episodic_mesh_context(q,original_vote);self.assertEqual(float(cue.norm()),0);self.assertEqual(meta['mesh_source_episode_ids'],[]);self.assertEqual(core._episodic_language_votes(q,[]),(original_vote,'actual'))
        core.chemistry.tick=18;cue,meta=core._episodic_mesh_context(q,original_vote);self.assertEqual(meta,original_meta)
    self.assertEqual(len(direct.rows),1);self.assertEqual(original_meta['mesh_source_episode_ids'],[4])
    core.chemistry.tick=17;full=QualifiedMemoryOmission(pos,'all_votes')
    with full.scope():
        self.assertEqual(core._episodic_language_votes(q,[]),({},'qualified_memory_token_cues_omitted'));self.assertEqual(core._last_pool_c_meta['mesh_source_episode_ids'],[])
        a.current=lambda:None;self.assertEqual(core._episodic_language_votes(q,[]),(original_vote,'actual'))
    self.assertEqual(len(full.rows),1)
