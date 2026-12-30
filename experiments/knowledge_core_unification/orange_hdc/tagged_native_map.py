"""Opt-in per-current-source MAP at stock native decoder, pinned Wave5 peer grammar."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import hashlib,functools
import numpy as np
import torch
import identity_native_adapter as donor
import identity_source_panel as panel
import identity_binding as ib
from hmce_identity_factor import OpaqueIdentityFactor
from native_context_map import atom
from ziwago.cortex.spiking_language import SpikingLanguageLoop
MODES=('stock','facet','literal','opaque')
PINS={'identity_native_adapter.py':'7054a9335bf82f1c48b78d6083ee9c7cc2ff8a1faa1339a2f45df88523cd9425','identity_source_panel.py':'6d8888398c6389ca15e84d46408ce583221223ccc6d2672f7309c1b6a46a1727'}
SEED=9153001
require=donor.require
make_atlas=donor.make_atlas

def verify_pins():
 for m in (donor,panel):
  p=Path(m.__file__);require(hashlib.sha256(p.read_bytes()).hexdigest()==PINS[p.name],'exact peer source grammar/adapter')

def selected(source):
 f=panel.parse(source.raw)
 if f is None:return None
 f,obs=donor.observations(source)
 role=f.query_marker.resolve(source.raw).decode();q=f.question.resolve(source.raw)
 facets=[v for v in ('badge color','signal animal')if v.encode() in q]
 require(len(facets)==1,'literal query facet')
 ix=[i for i,p in enumerate(f.participants)if p.grammatical_role==role]
 require(len(ix)==1,'literal query participant')
 return obs[ix[0]],f.participants[ix[0]],facets[0]

class CurrentFactor:
 def __init__(self,source,mode,dim):
  verify_pins();require(mode in MODES and type(dim)is int and dim>0,'counterfactual arm')
  self.mode=mode;self.dim=dim;self.ledger=None;self.pin=None;self.factor=None;self.receipt=None;self.obs=None;self.active=True;self.source=source;self.values=None;self.calls=0
  sel=selected(source);self.details={'source':source.source_id,'raw_sha':source.digest,'mode':mode,'qualified':sel is not None,'applied':False}
  if sel is None or mode=='stock':return
  obs,p,facet=sel;self.obs=obs;self.details.update(facet=facet,identity_span=[obs.identity.start,obs.identity.end],literal=obs.identity.text(obs.raw),role=p.grammatical_role)
  base=atom(dim,'peer-tagged-facet',facet).numpy()
  if mode=='literal':base=base*atom(dim,'peer-tagged-literal',self.details['literal']).numpy()
  elif mode=='opaque':
   self.ledger=ib.IdentityBinding(namespace='HMCE-UKC-native-identity',min_groups=2)
   try:
    self.pin=self.ledger.register(source.source_id,source.revision,source.source_id,source.raw)
    self.factor=OpaqueIdentityFactor(self.ledger,SEED,dim);self.receipt=self.factor.issue(obs,self.pin)
    self.details.update(anchor_digest=self.receipt.identity_digest,source_pin=self.receipt.claim_sha)
    base=base*self.receipt.vector()
   except BaseException:self.close();raise
  self.values=base.astype(np.int8).tobytes();self.details.update(applied=True,mask_sha=hashlib.sha256(self.values).hexdigest())
 def current(self):
  if not self.active:return False
  if self.factor is not None:return self.factor.current(self.receipt,self.obs,self.pin)
  return True
 def mask(self):
  require(self.current(),'stale or closed decoder source');self.calls+=1
  return None if self.values is None else np.frombuffer(self.values,dtype=np.int8)
 def close(self):
  if self.active:
   self.active=False
   if self.ledger is not None:self.ledger.atlas.close(self.ledger.owner)

class NativeScope:
 def __init__(self,core,atlas,mode,sources,emit,training=False):
  self.core=core;self.mode=mode;self.emit=emit;self.source_factor=None;self.stock=donor.NativeScope(core,atlas,'stock',sources,emit,training=training);self.training=training;self.calls=0
 def _close_factor(self):
  if self.source_factor is not None:
   f=self.source_factor;f.close();self.emit(dict(stage='tagged_map_end',**f.details,decoder_calls=f.calls));self.source_factor=None
 @contextmanager
 def scope(self):
  c=self.core;loop=c.spiking_language_loop;old_decoder=SpikingLanguageLoop.decoder_input
  require(getattr(loop,'decoder_axis',None)is None,'stock identity decoder axis required')
  with self.stock.scope():
   old_prepare=c._prepare_language_query
   @functools.wraps(old_prepare)
   def prepare(prompt,q_raw,*args,**kw):
    self.stock._thread();self._close_factor();src=self.stock.sources.get(prompt)
    require(src is not None and prompt.encode()==src.raw and (not self.training or src.split=='train'),'actual exact source/partition')
    # Base prepare verifies actual BPE and records actual CA3 stock result.
    result=old_prepare(prompt,q_raw,*args,**kw)
    self.source_factor=CurrentFactor(src,self.mode,loop.d_features);self.calls+=1
    self.emit(dict(stage='tagged_map_begin',**self.source_factor.details));return result
   def decoder(owner,vector):
    raw=old_decoder(owner,vector)
    if owner is not loop:return raw
    self.stock._thread();require(raw is vector and vector.shape[-1]==loop.d_features,'exact stock decoder input')
    f=self.source_factor
    if f is None:return raw
    v=f.mask()
    if v is None:return raw
    return raw*torch.from_numpy(v.copy()).to(raw)
   try:
    with patch.object(c,'_prepare_language_query',prepare),patch.object(SpikingLanguageLoop,'decoder_input',decoder):yield self
   finally:self._close_factor();require(self.calls==self.stock.calls,'actual source scope call parity')
