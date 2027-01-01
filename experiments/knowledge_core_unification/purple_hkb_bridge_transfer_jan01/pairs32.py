"""Actual paired source orientation proof and fit/cal support lineage."""
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
import json
from experiments.knowledge_core_unification.hkb.contract import Observation,encode,require
from experiments.knowledge_core_unification.hkb.superposition import Slot,_probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import ReadFrame
from experiments.knowledge_core_unification.hkb.body import _id
from lineage import full
from factor import sha
@dataclass(frozen=True)
class PairRef:
 keys:tuple
 fingerprint:str
 source_ids:tuple
 event_ids:tuple
@dataclass(frozen=True)
class Pair:
 before:object
 after:object
 ref:PairRef
 read_before:dict
 read_after:dict
 def wire(self):return dict(before=self.read_before,after=self.read_after,fingerprint=self.ref.fingerprint,source_authority=False,execution_permitted=False)
def read_pair(body,keys):
 require(type(keys)is tuple and len(keys)==2 and all(type(k)is tuple and len(k)==7 for k in keys),'typed source paired orientations')
 kf,kr=keys;require(kf[:4]==kr[:4] and kf[4]==kr[6] and kf[6]==kr[4] and body.owner.roles[kf[3]]==(kf[4],kf[6]),'invalid paired source orientation')
 body._source_ready();st=body._state()
 if st[1] is None:return None,'pending_memory'
 af=full(body.owner,kf);bf=full(body.owner,kr);ae=af.evidence;be=bf.evidence
 valid=bool(ae.status==be.status=='observed' and ae.identity==kr[5] and be.identity==kf[5] and ae.pins==be.pins and ae.events==be.events and ae.groups==be.groups and len(ae.groups)>=2 and ae.pins and af.paired.rows and bf.paired.rows and not (af.conflict_mask|bf.conflict_mask|af.insufficient_mask|bf.insufficient_mask))
 if not valid:return None,'unqualified_source_pair'
 rf=body.read(_probe(kf).wire());rb=body.read(_probe(kr).wire())
 for f,r,k in ((af,rf,kf),(bf,rb,kr)):
  require(type(r)is ReadFrame and r.factual['pins']==f.evidence.pins and r.geometry['status']=='recovered' and tuple(r.geometry['address'])==k and r.geometry['proof']==Slot.from_facts(k,f).proof and body.verify_read(r,_probe(k).wire()) and not r.proposal_authority and not r.execution_permitted,'actual source paired orientation geometry proof mismatch')
 require(body._state()==st,'source changed during paired read')
 sources=tuple(x[0] for x in ae.pins);events=tuple(sorted({_id(body.owner._active[sid][1].scope,body.owner._active[sid][1].event) for sid in sources}));fp=sha((keys,ae.pins,ae.groups,ae.events,bf.paired.rows,af.paired.rows,rb.geometry['proof'],rf.geometry['proof']))
 return Pair(bf.paired,af.paired,PairRef(keys,fp,sources,events),json.loads(rb.wire()),json.loads(rf.wire())),'observed'
class Support:
 """Frozen actual support references, full rebind after unrelated source epoch only."""
 def __init__(self,body,refs):
  require(type(refs)is tuple and refs and all(type(r)is PairRef for r in refs),'actual paired support refs required');body._source_ready();self.body=body;self.owner=body.owner;self.state=body._state();self.n=len(self.owner._journal);self.refs=refs;self.source_ids=frozenset(s for r in refs for s in r.source_ids);self.events=frozenset(e for r in refs for e in r.event_ids);self.keys=frozenset(k[:-1] for r in refs for k in r.keys);self.sha=sha(tuple((r.keys,r.fingerprint) for r in refs));self.retired=False;self._issued=(body,self.owner,refs,self.source_ids,self.events,self.keys,self.state,self.n,self.sha)
 def check(self):
  if self.retired:return 'support_invalidated'
  require(self._issued[:2]==(self.body,self.owner) and self.refs is self._issued[2] and self.source_ids is self._issued[3] and self.events is self._issued[4] and self.keys is self._issued[5] and self._issued[6:]==(self.state,self.n,self.sha),'untrusted support capability')
  self.body._source_ready();st=self.body._state()
  if st[1] is None:return 'support_pending'
  if st==self.state:return 'current'
  suffix=self.owner._journal[self.n:];require(st[0]-self.state[0]==len(suffix) and len(self.owner._journal)==self.body.gate.guard.journal_len,'noncontiguous support source journal')
  touch=False
  for op,raw in suffix:
   if op=='write':
    row=Observation.parse(raw,self.owner.parameters);sid=row.source;ev=_id(row.scope,row.event);touch|=sid in self.source_ids or ev in self.events or any(k in self.keys for k in self.owner._keys(row))
   elif op=='revoke':touch|=raw[0] in self.source_ids
   else:raise ValueError('unknown support source op')
  if touch:self.retired=True;return 'support_invalidated'
  # Exact current revalidation after unrelated source-only changes; no model refit.
  for ref in self.refs:
   pair,status=read_pair(self.body,ref.keys)
   if status!='observed' or pair.ref!=ref:self.retired=True;return 'support_invalidated'
  require(self.body._state()==st,'source changed during support rebind');self.state=st;self.n+=len(suffix);self._issued=(self.body,self.owner,self.refs,self.source_ids,self.events,self.keys,self.state,self.n,self.sha);return 'current_rebound'
 def wire(self):return dict(owner=self.body._namespace(),state=self.state,journal_len=self.n,source_proof_sha=self.sha,examples=len(self.refs),retired=self.retired)
