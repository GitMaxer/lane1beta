"""Experimental exact source-qualified no-credit native read; no dense base matvec."""
import hashlib,inspect,time,weakref
from dataclasses import dataclass
from unittest.mock import patch
import torch
from native_flat_scope import require,t_sha
from native_synaptic_bank import ExactSynapticBank,BankPermit
from layered_projector import Layer,Private,merge
from immutable_layered_projector import prepare_base,prepare_shared
from preassembled_tile_scores import prepare as tile_prepare,score as tile_score,unique_logical_bytes
from sparse_credit_ledger import full_digest
from ziwago.cortex.spiking_language import SpikingLanguageLoop,without_prediction_credit,_PREDICTIONS,_NO_PREDICTION_CREDIT
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
BASE_SHA='d3118b999227cceba7f571525169101db27ed02f277e06780783acb743823632'
COINCIDENCE_SHA='43ab30f9fca90b1a58560be99322768b73ab0bc1dd6e5e73de15ba81497781ee'
def code_pin(fn):return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
_PREPARED=weakref.WeakSet()
@dataclass(frozen=True,eq=False)
class NativeTiles:
    bank:object;key:str;record:object;native_pins:tuple;base_sha:str;generation:int;tile:object;shared_sha:str;private_digest:str;logical_bytes:int
def prepare(bank,key):
    require(type(bank)is ExactSynapticBank and torch.__version__=='2.6.0+cpu' and torch.get_num_threads()==1,'qualified exact native CPU owner')
    bank._base();require(not bank.active and bank.loop not in _PREDICTIONS,'quiescent actual native bank')
    require(code_pin(SpikingLanguageLoop.predict)==BASE_SHA and code_pin(CoincidenceLanguageLoop.predict)==COINCIDENCE_SHA,'reviewed exact native predict implementation')
    rec=bank.banks.get(key);require(rec is not None,'actual source private bank receipt')
    pc,pv,pins=rec;require(t_sha(pc)==pins[0]and t_sha(pv)==pins[1],'exact actual current private columns')
    W=bank.base;v=W[128:384].contiguous().clone()
    c=torch.where((W[:128].view(torch.int32)!=0).any(0)|(W[384:].view(torch.int32)!=0).any(0))[0].contiguous()
    require(len(c)<=4096,'bounded exact current shared outside-transition columns')
    sv=W[:,c].contiguous().clone();sh=Layer.build(t_sha(v),bank.commits,c,sv)
    require(full_digest(v,c,sv)==bank.base_sha,'exact streamed current native common W')
    cc,vv=merge(c,sv,pc,pv);require(full_digest(v,cc,vv)==pins[2],'exact streamed current private W')
    ph=Private.build(bank.loop,key,pins[2],sh,pc,pv);base=prepare_base(v);p=prepare_shared(base,sh,ph,bank.loop,key,pins[2]);tile=tile_prepare(p)
    bank._base();require(bank.banks.get(key)is rec and t_sha(pc)==pins[0]and t_sha(pv)==pins[1],'exact current source bank after prepare')
    z=NativeTiles(bank,key,rec,pins,bank.base_sha,bank.commits,tile,sh.sha,pins[2],unique_logical_bytes([tile]));_PREPARED.add(z);return z
def current(p,permit,supplier):
    b=p.bank
    require(type(p)is NativeTiles and p in _PREPARED and type(b)is ExactSynapticBank and b.banks.get(p.key)is p.record and b.base_sha==p.base_sha and b.commits==p.generation and type(permit)is BankPermit and permit.owner is b.loop and permit.key==p.key and type(permit.source_id)is str and permit.source_id and type(permit.revision)is int and permit.revision>=0 and type(permit.raw_sha)is str and len(permit.raw_sha)==64 and type(permit.fact_digest)is str and len(permit.fact_digest)==64 and permit.scope is not None and supplier() is permit,'current exact native prepared bank/source permit')
    c,v,pins=p.record;require(pins==p.native_pins and t_sha(c)==pins[0] and t_sha(v)==pins[1],'exact current native private payload')
    b._base()
def read(prepared,permit,supplier,out,native_predict=None):
    p=prepared;require(type(p)is NativeTiles,'exact prepared native tile object');b=p.bank;loop=b.loop
    require(not b.active and loop not in _PREDICTIONS and type(loop) in (SpikingLanguageLoop,CoincidenceLanguageLoop) and torch.__version__=='2.6.0+cpu'and torch.get_num_threads()==1,'quiescent reviewed exact no-credit native read')
    require(code_pin(SpikingLanguageLoop.predict)==BASE_SHA and code_pin(CoincidenceLanguageLoop.predict)==COINCIDENCE_SHA,'exact pinned base/concrete predictor code')
    current(p,permit,supplier);before=loop.export_dynamic_state_dict();original=SpikingLanguageLoop.predict;calls=0
    def receipt():
      return (loop,p.key,p.private_digest,p.generation,p.shared_sha)if supplier()is permit and b.banks.get(p.key)is p.record else None
    def base_predict(owner,co,ids,mode=None):
      nonlocal calls
      require(owner is loop and tuple(ids)==b.token_order and (mode or loop.mode)=='normal'and loop not in _PREDICTIONS and any(x is loop for x in _NO_PREDICTION_CREDIT.get()) and calls==0,'one exact full-order native no-credit branch')
      calls+=1;require(supplier()is permit,'current source before actual cortical features')
      features=loop.cortical_features(co,mode);_PREDICTIONS.pop(loop,None);loop.last_features=features.clone()
      if loop.collect_telemetry:
        loop.nonzero_feature_tokens=int(getattr(loop,'nonzero_feature_tokens',0))+int(loop.last_feature_norm>0.)
        loop.neural_spike_tokens=int(getattr(loop,'neural_spike_tokens',0))+int(loop.last_spike_nonzero)
        loop.eventless_tokens=int(getattr(loop,'eventless_tokens',0))+int(not loop.last_spike_nonzero)
      f=loop.decoder_input(features).to(b.base);return tile_score(p.tile,f,receipt).to(features)
    b.active=True
    try:
      with without_prediction_credit(loop),patch.object(SpikingLanguageLoop,'predict',base_predict):
        z=base_predict(loop,out,loop.token_ids) if type(loop)is SpikingLanguageLoop else (loop.predict(out,loop.token_ids)if native_predict is None else native_predict(out,loop.token_ids))
      require(calls==1 and loop not in _PREDICTIONS and SpikingLanguageLoop.predict is original,'exact actual native no-credit/post trace branch')
      current(p,permit,supplier)
    except BaseException:
      _PREDICTIONS.pop(loop,None);loop.load_dynamic_state_dict(before);raise
    finally:b.active=False
    return z
