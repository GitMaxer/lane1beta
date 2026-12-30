"""One-pass exact compact TDR compiler, strict complete source snapshot contract."""
import hashlib,json,time,threading,weakref
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import ziwago.core.sdr as sdr
import ziwago.cognition.language.tdr as tdr
from compact_tdr import CompactRows,CompactPostings,PackedIndex,encoder_pin
from ziwago.organism.trainer_handoff import data_sha256
from osc_recognition import require
E=sdr.CompositionalVSABPEEncoder;H=sdr.HashedCorticalSDREncoder
ES=('n_base','n_sdr','n_modules','bins_per_module','active_per_module','d_out','vocab_size');ET=('base_active_bins','w_proj','module_offsets');EM=('vocab','id_to_token','bpe_children','bpe_ranks');HS=('vocab_size','n_sdr','n_modules','bins_per_module','active_per_module','d_micro','window_size','learn_updates');HT=('micro_weights','hash_primes','hash_primes2','hash_offsets','window_arange','module_base')
METHODS={cls:{k:v for k,v in vars(cls).items()if callable(v)}for cls in (E,H)}
FILE_PINS={Path(m.__file__):hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()for m in(sdr,tdr)}

def _int(x):return type(x)is int

def fast_pin(e):
 require(type(e)is E and type(e.hashed_sdr)is H,'exact encoder types');h=e.hashed_sdr
 require(set(vars(e))==set(ES+ET+EM+('hashed_sdr',))and set(vars(h))==set(HS+HT),'unexpected native source schema')
 require(all(getattr(cls,k)is v for cls,methods in METHODS.items()for k,v in methods.items()),'unreviewed native encoder code')
 require(all(hashlib.sha256(p.read_bytes()).hexdigest()==v for p,v in FILE_PINS.items()),'current source file changed')
 require(all(_int(getattr(e,k))for k in ES)and all(_int(getattr(h,k))for k in HS),'exact source scalar types')
 require(all(type(getattr(e,k))is torch.Tensor for k in ET)and all(type(getattr(h,k))is torch.Tensor for k in HT),'exact source tensor types')
 for name in EM:require(type(getattr(e,name))is dict,'exact BPE map type')
 require(all(type(k)is str and _int(v)for k,v in e.vocab.items()) and all(_int(k)and type(v)is str for k,v in e.id_to_token.items()),'exact BPE vocab types')
 require(all(_int(k)and type(v)is tuple and len(v)==2 and all(_int(x)for x in v)for k,v in e.bpe_children.items()),'exact role/context token children')
 require(all(type(k)is tuple and len(k)==2 and all(type(x)is str for x in k)and _int(v)for k,v in e.bpe_ranks.items()),'exact BPE ranks')
 m=hashlib.sha256(b'lane.orange.fast-tdr-source.v1\0');body=[[(k,getattr(e,k))for k in ES],[(k,getattr(h,k))for k in HS],[(k,sorted(getattr(e,k).items()))for k in EM],[(str(p.name),v)for p,v in sorted(FILE_PINS.items(),key=lambda z:z[0].name)]];m.update(json.dumps(body,ensure_ascii=True,separators=(',',':'),allow_nan=False).encode());m.update(data_sha256({**{k:getattr(e,k)for k in ET},**{k:getattr(h,k)for k in HT}}).encode());return m.hexdigest()

def packed_pin(i):
 m=hashlib.sha256(b'lane.orange.compact-tdr-data.v1\0')
 for a in(i._sdr_bits.offset,i._sdr_bits.data,i._inverted.offset,i._inverted.data):
  require(a.flags.c_contiguous and not a.flags.writeable,'packed geometry not immutable');m.update(str(a.dtype).encode());m.update(np.asarray(a.shape,dtype='<i8').tobytes());m.update(a.tobytes())
 m.update(data_sha256(i._vsa).encode());m.update(json.dumps([i.token_ids,sorted(i.token_to_col.items())],separators=(',',':')).encode());return m.hexdigest()

def _make_rows(cls,off,data):
 q=object.__new__(cls);q.offset=np.ascontiguousarray(off,dtype=np.int32);q.data=np.ascontiguousarray(data,dtype=np.uint16);q.offset.setflags(write=False);q.data.setflags(write=False);return q

@torch.no_grad()
def compile_index(e,ids):
 require(type(ids)is tuple and 0<len(ids)<=65536 and len(set(ids))==len(ids)and all(_int(x)and x>=0 for x in ids),'frozen token inventory');require(e.n_sdr<=65536 and e.w_proj.device.type=='cpu'and e.w_proj.dtype==torch.float32,'reviewed CPU code compiler');n=len(ids);maxbits=e.n_modules*e.active_per_module;require(0<maxbits<=128,'bounded actual active width');rows=np.empty((n,maxbits),dtype=np.uint16);lens=np.zeros(n,dtype=np.int32);vec=torch.empty((n,e.d_out),dtype=torch.float32);tag=e._fallback_tag_bins()
 for i,t in enumerate(ids):
  bins=e._token_bins(t,fallback_tag=tag);idx=torch.unique((bins.long()+e.module_offsets).reshape(-1),sorted=True);require(0<len(idx)<=maxbits and int(idx.min())>=0 and int(idx.max())<e.n_sdr,'actual token code geometry');lens[i]=len(idx);rows[i,:len(idx)]=idx.numpy();vec[i]=F.normalize(e.w_proj[:,idx].sum(dim=-1).detach().float(),p=2,dim=0)
 offsets=np.concatenate(([0],np.cumsum(lens,dtype=np.int64)));flat=rows[np.arange(maxbits)[None,:]<lens[:,None]];require(len(flat)==offsets[-1],'complete native row inventory');cols=np.repeat(np.arange(n,dtype=np.uint16),lens);order=np.argsort(flat,kind='stable');counts=np.bincount(flat.astype(np.int64),minlength=e.n_sdr);postoff=np.concatenate(([0],np.cumsum(counts)));packed=object.__new__(PackedIndex);tdr.TokenCandidateIndex.__init__(packed,e);packed.token_ids=list(ids);packed.token_to_col={t:i for i,t in enumerate(ids)};packed._sdr_bits=_make_rows(CompactRows,offsets,flat);packed._inverted=_make_rows(CompactPostings,postoff,cols[order]);packed._vsa=vec;packed._vsa_sha=data_sha256(vec);return packed

class FastTDRWindow:
 def __init__(self,e,ids):
  self.encoder=weakref.ref(e);self.tid=threading.get_ident();self.ids=ids;self.closed=False;self.broken=False;self.source=fast_pin(e);t=time.perf_counter();self.index=compile_index(e,ids);self.build_s=time.perf_counter()-t;self.packed=packed_pin(self.index);self._check(e)
 def _check(self,e):
  require(not self.closed and not self.broken and self.encoder()is e and threading.get_ident()==self.tid,'expired/foreign/thread TDR window')
  try:require(fast_pin(e)==self.source and packed_pin(self.index)==self.packed and tuple(self.index.token_ids)==self.ids,'stale/corrupt compact token source')
  except BaseException:self.broken=True;raise
 def query(self,e,queries):
  require(type(queries)is tuple and 1<=len(queries)<=128,'bounded TDR window');t=time.perf_counter();self._check(e);val=time.perf_counter()-t;t=time.perf_counter();out=tuple(self.index.propose(q,p,self.ids,**kw)for q,p,kw in queries);score=time.perf_counter()-t;t=time.perf_counter();self._check(e);return out,val+time.perf_counter()-t,score
 def close(self):self.closed=True
