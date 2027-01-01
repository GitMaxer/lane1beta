"""Bounded current-generation immutable raw HKB address read session.
Detached reference, no runtime monkeypatch and no persistent decoded memory.
"""
from dataclasses import asdict
from hashlib import sha256
import numpy as np
from ..hkb.contract import Query,require
from ..hkb.joint import factual
from ..hkb.superposition import address,Slot,_probe,values,TOL
from ..hkb.affine_capacity import _valid_key
from ..hkb.hybrid_pages import HybridMemory,HybridPage
from ..purple_hkb_public_interface_jan01.interface import ReadFrame
from ..purple_hkb_complete_issuance_jan01.complete import _blocks,_same_field
from ..purple_hkb_delta_issuance_jan01.issuance import policy
from ..purple_hkb_delta_issuance_jan01.directory import seal
from .composed_palette import ComposedMemory
from .composition_batch import compose_many

class RawAddressSession:
 def __init__(self,interface):
  self.original=interface;self.owner=interface.owner;self.gate=interface.gate;self.issued=self.gate.issued;self.m=self.issued.memory
  if type(self.m)is not HybridMemory or not self.issued.current() or self.m._validated_generation!=self.m.generation:raise ValueError('raw hybrid issuance not current')
  self.epoch=self.issued.epoch;self.generation=self.issued.generation;self.root=self.issued.root;self.source_directory=seal(self.root);self.pages=self.issued.pages;self.policy=self.gate.policy
  self.guard=self.gate.guard;self.closed=False;self.directory={};self.snapshots=[];self.cache={}
  self.full_validations=1;self.page_decodes=0;self.page_hits=0;self.address_checks=0;self.reads=0;self.fast_checks=0;self.peak_decoded_fields=0;self.peak_decoded_rows=0
  for i,p in enumerate(self.pages):
   if type(p)is not HybridPage:raise ValueError('unexpected raw page')
   snapshot=(p,p.signal,p.slots,p.mode,tuple((s,s.key,s.mask,s.proof)for s in p.slots));self.snapshots.append(snapshot)
   for j,s in enumerate(p.slots):
    if s.key in self.directory:raise ValueError('duplicate raw address')
    self.directory[s.key]=(i,j)
  if not self.fast_current():raise ValueError('changed raw issuance')
 def fast_current(self):
  self.fast_checks+=1;g=self.gate;m=self.m;s=self.issued
  try:
   return (not self.closed and self.original.gate is g and self.original.owner is self.owner and g.owner is self.owner and g.issued is s and g.pending is None and g.guard is self.guard and g.guard.current() and g.guard.epoch==self.epoch==m.epoch and m.owner is self.owner and s.root is self.root and s.epoch==self.epoch and s.generation==self.generation==m.generation==m._validated_generation and s.pages is self.pages and _blocks(m)is self.pages and policy(m)==self.policy==g.policy and m.current())
  except (ValueError,TypeError,AttributeError):return False
 def pin(self):
  if not self.fast_current():raise ValueError('raw address session stale')
  return self.epoch,self.generation
 def _page_current(self,i):
  p,signal,slots,mode,records=self.snapshots[i]
  return self.pages[i]is p and p.signal is signal and p.slots is slots and p.mode==mode and len(slots)==len(records) and all(s is old and s.key==k and s.mask==mask and s.proof==proof for s,(old,k,mask,proof)in zip(slots,records))
 def decode_page(self,page):return page.unbind(self.m.seed)
 def recover(self,key):
  if not self.fast_current():return 'stale',None
  if not _valid_key(key)or key not in self.directory:return 'missing',None
  i,j=self.directory[key]
  if not self._page_current(i):return 'interference',None
  p=self.pages[i];s=p.slots[j]
  if i not in self.cache:
   self.page_decodes+=1;self.cache[i]=self.decode_page(p)
   self.peak_decoded_fields=max(self.peak_decoded_fields,sum(len(x)for x in self.cache.values()if x is not None))
   self.peak_decoded_rows=max(self.peak_decoded_rows,sum(len(f.rows)for x in self.cache.values()if x is not None for f in x.values()))
  else:self.page_hits+=1
  decoded=self.cache[i]
  if decoded is None or key not in decoded:return 'interference',None
  # Recompute actual live source fact per addressed field, same stock check.
  self.address_checks+=1;f=factual(self.owner,_probe(key))
  if not self.fast_current()or not self._page_current(i)or Slot.from_facts(key,f)!=s or not f.paired.rows or np.max(np.abs(values(decoded[key])-values(f.paired)))>TOL:return 'interference',None
  return 'recovered',decoded[key]
 def read(self,packet):
  epoch,gen=self.pin();q=Query.parse(packet);f=factual(self.owner,q);self.reads+=1
  facts=asdict(f.evidence)|{'micro_mask':hex(f.micro_mask),'level_mask':hex(f.level_mask),'conflict_mask':hex(f.conflict_mask),'insufficient_mask':hex(f.insufficient_mask),'known_levels':f.levels}
  geometry=dict(status='unavailable',address=None,levels=(),relations=(),proof=None)
  if not q.uncertain and len(q.orientations)==1:
   k=address(q);status,decoded=self.recover(k)
   if status=='recovered' and (not f.paired.rows or not _same_field(decoded,f.paired)):status='interference';decoded=None
   geometry['status']=status
   if status=='recovered':
    slot=Slot.from_facts(k,f)
    geometry.update(address=k,levels=tuple((i,l)for i,l,_ in decoded.rows),relations=tuple((i,v)for i,_,v in decoded.rows),proof=slot.proof)
  require(self.pin()==(epoch,gen),'raw source changed during read')
  return ReadFrame(self.owner._owner.namespace,epoch,gen,self.source_directory,sha256(packet).hexdigest(),facts,geometry,dict(status=f.evidence.status,unknown_mask=hex(f.unknown_mask),confidence=None))
 def finalize(self):
  # Full issued current() includes complete content digest, owner/policy/page
  # identity and source guard. No cached decoded values escape this session.
  self.full_validations+=1
  good=self.fast_current() and all(self._page_current(i)for i in range(len(self.pages)))and self.issued.current()and seal(self.issued.root)==self.source_directory
  self.cache.clear();self.directory.clear();self.closed=True
  return bool(good)
 def metrics(self):
  return dict(full_issued_validations=self.full_validations,page_decodes=self.page_decodes,page_cache_hits=self.page_hits,address_live_facts=self.address_checks,read_frames=self.reads,fast_current_checks=self.fast_checks,peak_ephemeral_decoded_fields=self.peak_decoded_fields,peak_ephemeral_decoded_rows=self.peak_decoded_rows)

class SessionView(ComposedMemory):
 def pin(self):return self.interface.pin()

def compose_many_raw(memory,theta,theta_sha,requests,**limits):
 """Whole-batch exact-proof output only after successful final validation."""
 try:s=RawAddressSession(memory.interface)
 except (ValueError,TypeError,AttributeError):return dict(status='raw_page_preflight_refusal',receipts=(),metrics={},source_authority=False,execution_permitted=False)
 try:
  view=SessionView(memory.width,s)
  result=compose_many(view,theta,theta_sha,requests,**limits)
  good=s.finalize()
  metrics=result['metrics']|s.metrics()
  if not good:return dict(status='raw_page_generation_changed',receipts=(),metrics=metrics,source_authority=False,execution_permitted=False)
  return result|dict(metrics=metrics)
 except (ValueError,TypeError,AttributeError,OverflowError):
  s.finalize()
  return dict(status='raw_page_session_refusal',receipts=(),metrics=s.metrics(),source_authority=False,execution_permitted=False)
 finally:
  if not s.closed:s.finalize()
