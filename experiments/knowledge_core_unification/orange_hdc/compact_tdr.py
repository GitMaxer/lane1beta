"""Read-only exact native TDR compact SDR row/posting window."""
import contextlib,hashlib,threading,weakref,sys,time,json
from unittest.mock import patch
import numpy as np
import torch
import ziwago.cognition.language.tdr as tdr
from ziwago.core.sdr import CompositionalVSABPEEncoder,HashedCorticalSDREncoder
from ziwago.organism.trainer_handoff import data_sha256
from osc_recognition import require

# Explicit exact code identities; research window refuses altered instance methods.
METHODS=(CompositionalVSABPEEncoder.encode_token_id,CompositionalVSABPEEncoder.project_token_to_cortex,CompositionalVSABPEEncoder._token_bins,HashedCorticalSDREncoder.encode_tokens)
def encoder_pin(e):
 require(type(e)is CompositionalVSABPEEncoder and type(e.hashed_sdr)is HashedCorticalSDREncoder,'exact native encoder owner')
 require(all(getattr(obj,name).__func__ is fn for obj,name,fn in ((e,'encode_token_id',METHODS[0]),(e,'project_token_to_cortex',METHODS[1]),(e,'_token_bins',METHODS[2]),(e.hashed_sdr,'encode_tokens',METHODS[3]))),'unreviewed token encoder methods')
 scalars={k:v for k,v in vars(e).items()if type(v)in(int,str,bool,float,type(None))};tensors={k:v for k,v in vars(e).items()if type(v)is torch.Tensor};h=e.hashed_sdr;hs={k:v for k,v in vars(h).items()if type(v)in(int,str,bool,float,type(None))};ht={k:v for k,v in vars(h).items()if type(v)is torch.Tensor};maps={k:sorted(v.items())for k,v in vars(e).items()if type(v)is dict}
 return data_sha256(dict(scalars=scalars,tensors=tensors,hashed_scalars=hs,hashed_tensors=ht,maps=maps))
class CompactRows:
 def __init__(self,rows,upper):
  require(type(upper)is int and 0<upper<=65536,'uint16 domain');lens=np.array([len(x)for x in rows],dtype=np.int64);off=np.concatenate(([0],np.cumsum(lens)));require(off[-1]<=2**31-1,'offset bound');flat=np.fromiter((i for row in rows for i in row),dtype=np.int64,count=int(off[-1]));require(not len(flat)or (flat.min()>=0 and flat.max()<upper),'row index domain');self.offset=off.astype(np.int32);self.data=flat.astype(np.uint16);self.offset.setflags(write=False);self.data.setflags(write=False)
 def __len__(self):return len(self.offset)-1
 def __getitem__(self,i):return self.data[self.offset[i]:self.offset[i+1]]
 @property
 def nbytes(self):return self.offset.nbytes+self.data.nbytes
class CompactPostings(CompactRows):
 def get(self,i,default=()):return self[i]if 0<=i<len(self)else default

def compact_rank(inverted,qbits,n,limit):
 if not isinstance(inverted,CompactPostings):return tdr._pool_a_reference(inverted,qbits,n,limit)
 if not limit:return []
 postings=[inverted.get(bit,())for bit in qbits];total=sum(map(len,postings))
 if not total:return []
 if total>2_000_000:return [int(x)for x in tdr._pool_a_reference(inverted,qbits,n,limit)]
 flat=np.concatenate(postings);hist=np.bincount(flat.astype(np.int64),minlength=n);pos=np.flatnonzero(hist)
 if len(pos)>limit:
  scores=hist[pos];cutoff=np.partition(scores,len(scores)-limit)[len(scores)-limit];strong=pos[scores>cutoff];tie=pos[scores==cutoff][:limit-len(strong)];pos=np.concatenate((strong,tie))
 return pos[np.lexsort((pos,-hist[pos]))].tolist()
class PackedIndex(tdr.TokenCandidateIndex):
 def __init__(self,reference,n_sdr):
  super().__init__(reference.encoder);self.token_ids=list(reference.token_ids);self.token_to_col=dict(reference.token_to_col);self._sdr_bits=CompactRows(reference._sdr_bits,n_sdr);self._inverted=CompactPostings([reference._inverted.get(i,())for i in range(n_sdr)],len(self.token_ids));self._vsa=reference._vsa.detach().clone();self._vsa_sha=data_sha256(self._vsa)
  for i,b in enumerate(reference._sdr_bits):require(np.array_equal(self._sdr_bits[i],b),'row pack exact')
  for i in range(n_sdr):require(np.array_equal(self._inverted[i],reference._inverted.get(i,())),'postings pack exact')
 def ensure_vocab(self,token_ids):require(tuple(map(int,token_ids))==tuple(self.token_ids),'frozen index vocabulary changed')
 def propose(self,*args,**kwargs):
  prior=tdr._pool_a_rank
  def rank(inv,q,n,k):return compact_rank(inv,q,n,k)if isinstance(inv,CompactPostings)else prior(inv,q,n,k)
  with patch.object(tdr,'_pool_a_rank',rank):return super().propose(*args,**kwargs)
class TDRWindow:
 def __init__(self,encoder,ids):
  require(type(ids)is tuple and 0<len(ids)<=65536 and len(set(ids))==len(ids)and all(type(x)is int and x>=0 for x in ids),'frozen actual vocab');self.encoder=weakref.ref(encoder);self.tid=threading.get_ident();self.ids=ids;self.closed=False;self.broken=False;self.pin=encoder_pin(encoder);t=time.perf_counter();self.reference=tdr.TokenCandidateIndex(encoder);self.reference.ensure_vocab(ids);self.native_build_s=time.perf_counter()-t;require(encoder_pin(encoder)==self.pin,'source changed during native build');t=time.perf_counter();self.index=PackedIndex(self.reference,encoder.n_sdr);self.pack_s=time.perf_counter()-t;self._check(encoder)
 def _check(self,e):
  require(not self.closed and not self.broken and self.encoder()is e and threading.get_ident()==self.tid,'expired/foreign/thread TDR window')
  try:require(encoder_pin(e)==self.pin and data_sha256(self.index._vsa)==self.index._vsa_sha and tuple(self.index.token_ids)==self.ids,'stale source index')
  except BaseException:self.broken=True;raise
 def query(self,e,queries):
  require(type(queries)is tuple and 1<=len(queries)<=128,'bounded TDR window');t=time.perf_counter();self._check(e);validation=time.perf_counter()-t;t=time.perf_counter();out=tuple(self.index.propose(q,p,self.ids,**kw)for q,p,kw in queries);scoring=time.perf_counter()-t;t=time.perf_counter();self._check(e);return out,validation+time.perf_counter()-t,scoring
 def close(self):self.closed=True

def structure_bytes(reference):
 seen=set()
 def size(x):
  if id(x)in seen:return 0
  seen.add(id(x));n=sys.getsizeof(x)
  if isinstance(x,dict):return n+sum(size(k)+size(v)for k,v in x.items())
  if isinstance(x,(tuple,list)):return n+sum(size(v)for v in x)
  return n
 return size(reference._sdr_bits)+size(reference._inverted)
