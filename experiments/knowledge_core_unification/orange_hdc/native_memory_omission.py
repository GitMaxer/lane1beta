"""Research-only qualified actual native memory cue omission; no false cue or output override."""
from contextlib import contextmanager
from unittest.mock import patch
import copy
import torch
from native_flat_scope import require
class QualifiedMemoryOmission:
    def __init__(self,position,mode):
        require(mode in ('direct','all_votes') and position.enabled,'explicit qualified position scope')
        self.p=position;self.a=position.adapter;self.mode=mode;self.rows=[]
    def qualified(self):
        a=self.a;core=a.core
        if a.bridge.active is None or not self.p.rows:return None
        r=self.p.rows[-1];proof=a.current()
        if proof is None or r['source']!=proof['source_id']or r['physical_tick']!=core.chemistry.tick or r['status']!='qualified_position_return':return None
        return proof,r
    @contextmanager
    def scope(self):
        a=self.a;core=a.core
        if self.mode=='direct':
            old=core._episodic_mesh_context
            def call(q,votes):
                cue,meta=old(q,votes);qualified=self.qualified()
                if qualified is None or not votes:return cue,meta
                proof,r=qualified;require(a.current()==proof,'exact source at direct episodic omission')
                norm=float(cue.detach().float().norm())
                if norm==0:return cue,meta
                fresh=copy.deepcopy(meta);fresh.update(cue_norm=0.,mesh_source_episode_ids=[],retrieval_status='qualified_direct_episodic_cue_omitted')
                self.rows.append(dict(source=r['source'],physical_tick=r['physical_tick'],prefix=r['prefix'],mode=self.mode,original_cue_norm=norm,returned_cue_norm=0.,original_provenance=copy.deepcopy(meta),original_votes=dict(votes)))
                return torch.zeros_like(cue),fresh
            with patch.object(core,'_episodic_mesh_context',call):yield self
        else:
            old=core._episodic_language_votes
            def call(q,prefix):
                votes,status=old(q,prefix);qualified=self.qualified()
                if qualified is None or not votes:return votes,status
                proof,r=qualified;require(a.current()==proof,'exact source at full memory vote omission')
                meta=copy.deepcopy(core._last_pool_c_meta);self.rows.append(dict(source=r['source'],physical_tick=r['physical_tick'],prefix=list(prefix),mode=self.mode,original_votes=dict(votes),original_provenance=meta,returned_votes={}))
                core._last_pool_c_meta={**meta,'status':'qualified_memory_token_cues_omitted','raw_candidates':0,'mesh_source_episode_ids':[]}
                return {},'qualified_memory_token_cues_omitted'
            with patch.object(core,'_episodic_language_votes',call):yield self
