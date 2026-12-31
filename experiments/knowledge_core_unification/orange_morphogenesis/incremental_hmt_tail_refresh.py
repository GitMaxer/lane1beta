"""M440 exact local native HMT codebook repair after hashed SDR plasticity.
Base leaves, BPE merge graph, native hash metadata and projection must stay
identical. Only keys whose actual module5–7 WTA windows touch changed
micro-weight cells need recomputation; static base/fallback and head rows
remain exact. No approximation, runtime replacement or semantic claim.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
import torch
from ziwago.core import harmonic_microzones as h
from .hmt_prefix_composer import generation,tensor_pin,HMTPrefixComposer
from .harmonic_sparse_postings import _freeze

def static_pin(enc):
    g=generation(enc);s=enc.hashed_sdr
    return (g[0],g[3],g[4],g[5],g[6],enc.n_modules,enc.bins_per_module,enc.active_per_module,enc.d_out,s.d_micro,tuple(tensor_pin(getattr(s,k))for k in('hash_primes','hash_primes2','hash_offsets','window_arange','module_base')))

def _cells(s,keys):
    # Exact same int64 native window/phase arithmetic as encode_tokens.
    t=torch.as_tensor(np.asarray(keys,dtype=np.int64).copy()).view(-1,1)+1;h1r=t*s.hash_primes.unsqueeze(0)+s.hash_offsets.unsqueeze(0);h1=(h1r^(h1r>>13)^(h1r>>7)).abs();h2r=t*s.hash_primes2.unsqueeze(0)+s.hash_offsets.unsqueeze(0)*31;h2=((h2r^(h2r>>11)^(h2r>>5)).abs()*2+1)
    start=h1%256;step=h2%256;w=s.window_arange.view(1,1,-1);bins=(start.unsqueeze(-1)+w*step.unsqueeze(-1))%256;phase=(((h1>>8)^(h2>>4))%s.d_micro).unsqueeze(-1);chan=(phase+w*5)%s.d_micro
    cells=(((torch.arange(8).view(1,8,1)*256+bins)*s.d_micro+chan)[:,5:,:]).detach().cpu().numpy();dtype=np.uint16 if s.micro_weights.numel()<=65536 else np.uint32
    return cells.astype(dtype)

def _tail(s,keys):
    out=[];keys=np.asarray(keys,dtype=np.int64)
    for i in range(0,len(keys),128):
        sd=s.encode_tokens(torch.as_tensor(keys[i:i+128].copy()),learn=False);v=np.stack([sd[:,m*256:(m+1)*256].topk(5,dim=-1).indices.detach().cpu().numpy()for m in (5,6,7)],axis=1);out.append(np.sort(v,axis=-1).astype(np.uint8))
    return np.concatenate(out,axis=0)if out else np.empty((0,3,5),np.uint8)
@dataclass(frozen=True)
class TailRefreshReceipt:
    source_before:tuple
    source_after:tuple
    changed_weight_cells:int
    affected_keys:int
    recomputed_rows:int
    changed_address_rows:int
    execution_permitted:bool=False

class TailRefreshIndex:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable prepared tail owner')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable prepared tail owner')
        object.__delattr__(self,key)
    def __init__(self,enc,table,*,cache_cells=False):
        if type(table)is not h.NativeMicrozoneTable or table.geometry!=h.GEOMETRY_ID or table.token_ids!=tuple(range(enc.vocab_size))or enc.base_active_bins.device.type!='cpu' or enc.hashed_sdr.micro_weights.dtype!=torch.float32:raise ValueError('full canonical CPU native source required')
        self.static=static_pin(enc);self.source=generation(enc);self.weights=_freeze(enc.hashed_sdr.micro_weights.detach().cpu().contiguous().numpy());B=h._canonical_bins(table.bins);C=np.asarray(table.coordinates)
        if B.shape!=(enc.vocab_size,8,5)or C.shape!=(enc.vocab_size,8,8)or C.dtype not in (np.dtype('float32'),np.dtype('float64')):raise ValueError('canonical source table shape and dtype')
        # A caller-supplied snapshot may have a correct changing tail but
        # forged static rows or sketch. Verify the entire source once, not
        # merely the changing tail. This cost is preparation, not refresh.
        expected,_=HMTPrefixComposer(enc).compile(table.token_ids)
        if not np.array_equal(B,expected.bins)or not np.array_equal(C,h.encode(expected.bins,dtype=C.dtype)):raise ValueError('source table differs from current native address and coordinates')
        self.table=h.NativeMicrozoneTable(table.token_ids,_freeze(B),_freeze(C));total=enc.base_active_bins.detach().cpu().numpy().astype(np.int64).sum((1,2));tail_rows=[];tailkeys=[]
        for tid in table.token_ids:
            if tid<enc.n_base:continue
            leaves=enc.decompose_to_base_tokens(tid)
            if len(leaves)<2 or any(x<0 or x>=enc.n_base for x in leaves):continue
            key=0
            for pos,x in enumerate(leaves):key=(key*1315423911+int(total[x])+(pos+1)*2654435761)&0x7fffffff
            tail_rows.append(tid);tailkeys.append(key%enc.vocab_size)
        self.rows=_freeze(np.asarray(tail_rows,dtype=np.int32));keys,inv=np.unique(tailkeys,return_inverse=True);self.keys=_freeze(keys.astype(np.int64));self.inverse=_freeze(inv.astype(np.int32));self.cells=_freeze(_cells(enc.hashed_sdr,self.keys))if cache_cells else None
        exact=_tail(enc.hashed_sdr,self.keys)
        if not np.array_equal(exact[self.inverse],self.table.bins[self.rows,5:,:])or generation(enc)!=self.source or static_pin(enc)!=self.static:raise ValueError('source changed during exact preparation')
        self._sealed=True
    def logical_bytes(self):return self.rows.nbytes+self.keys.nbytes+self.inverse.nbytes+self.weights.nbytes+(0 if self.cells is None else self.cells.nbytes)
    def refresh(self,enc,*,expected_source):
        if expected_source!=self.source or static_pin(enc)!=self.static:raise ValueError('static source geometry/owner changed; full refresh required')
        newsource=generation(enc);rng=torch.random.get_rng_state().clone();raw=np.ascontiguousarray(enc.hashed_sdr.micro_weights.detach().cpu().numpy());changed=raw.view(np.uint32).ravel()!=self.weights.view(np.uint32).ravel();cells=self.cells if self.cells is not None else _cells(enc.hashed_sdr,self.keys)
        affected=changed[cells].any(axis=(1,2));affected_keys=np.flatnonzero(affected);rowpos=np.flatnonzero(affected[self.inverse]);rows=self.rows[rowpos];tail=_tail(enc.hashed_sdr,self.keys[affected_keys]);B=self.table.bins.copy();C=self.table.coordinates.copy()
        if len(rows):
            k=np.searchsorted(affected_keys,self.inverse[rowpos]);B[rows,5:,:]=tail[k];delta=np.any(B[rows]!=self.table.bins[rows],axis=(1,2));actual=rows[delta];C[actual]=h.encode(B[actual],dtype=C.dtype)
        else:actual=np.empty(0,dtype=np.int32)
        if generation(enc)!=newsource or static_pin(enc)!=self.static or not torch.equal(rng,torch.random.get_rng_state()):raise ValueError('native source advanced during refresh')
        return h.NativeMicrozoneTable(self.table.token_ids,_freeze(B),_freeze(C)),TailRefreshReceipt(self.source,newsource,int(changed.sum()),len(affected_keys),len(rows),len(actual))
