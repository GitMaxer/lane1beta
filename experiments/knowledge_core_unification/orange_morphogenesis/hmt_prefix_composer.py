"""M408: exact detached prefix factorization of native BPE address binding.
The ordered base-leaf witness is essential; harmonic coordinates alone
cannot reconstruct collision-probed modular binding or hashed tail. Prefix
state stores ordered modular sums and rolling hash, not semantic facts.
Caller must hold exclusive encoder; generation and RNG checked before/
after a batch. No native production path replacement.
"""
from hashlib import sha256
from threading import RLock
import numpy as np
import torch
from ziwago.core import harmonic_microzones as h

def tensor_pin(t):return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def generation(encoder):
    return (tensor_pin(encoder.base_active_bins),tensor_pin(encoder.hashed_sdr.micro_weights),encoder.hashed_sdr.learn_updates,tensor_pin(encoder.w_proj),encoder.n_base,encoder.vocab_size,sha256(repr(tuple(sorted(encoder.bpe_children.items()))).encode()).hexdigest())
def _fix_collision(a):
    out=[]
    for v in a:
        x=int(v)%256
        while x in out:x=(x+37)%256
        out.append(x)
    return out
class HMTPrefixComposer:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable prepared prefix source')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable prepared prefix source')
        object.__delattr__(self,key)
    def __init__(self,encoder):
        if (encoder.n_modules,encoder.bins_per_module,encoder.active_per_module,encoder.d_out)!=(8,256,5,64)or encoder.base_active_bins.dtype!=torch.uint8 or encoder.base_active_bins.device.type!='cpu':raise ValueError('native CPU 8x256x5 geometry')
        self.encoder=encoder;self._generation=generation(encoder);raw=encoder.base_active_bins.detach().contiguous().numpy();self.base=np.frombuffer(raw.tobytes(),dtype=np.uint8).reshape(raw.shape);self.total=np.frombuffer(self.base.astype(np.int64).sum(axis=(1,2)).tobytes(),dtype=np.int64);self.lock=RLock();self._sealed=True
    def compile(self,token_ids):
        with self.lock:
            if generation(self.encoder)!=self._generation:raise ValueError('source encoder generation differs')
            rng=torch.random.get_rng_state().clone();enc=self.encoder;rows=[];valid=[];cache={};work=0;naive=0;tail=[]
            for token in token_ids:
                if type(token)is not int or token<0:raise ValueError('explicit native token id')
                leaves=(token,)if token<enc.n_base else tuple(enc.decompose_to_base_tokens(token))
                if not leaves or len(leaves)>512 or any(v<0 or v>=enc.n_base for v in leaves):
                    # Preserve fallback namespace through native owner, not a
                    # guessed harmonic alias.
                    rows.append(enc._token_bins(token).detach().cpu().numpy().copy());valid.append(token);continue
                if len(leaves)==1:rows.append(self.base[leaves[0]].copy());valid.append(token);continue
                naive+=len(leaves)-1
                prefix=(leaves[0],);a=self.base[leaves[0]]
                acc3,acc4=a[3].astype(np.int64),a[4].astype(np.int64);key=(int(self.total[leaves[0]])+2654435761)&0x7fffffff
                if prefix not in cache:cache[prefix]=(acc3,acc4,key)
                for pos,leaf in enumerate(leaves[1:],start=1):
                    prefix=prefix+(leaf,)
                    if prefix not in cache:
                        b=self.base[leaf].astype(np.int64);x,y,z=cache[prefix[:-1]]
                        cache[prefix]=((x+np.roll(b[3],pos%5)+pos*13)%256,(y+np.roll(b[4],2*pos%5)+pos*29)%256,(z*1315423911+int(self.total[leaf])+(pos+1)*2654435761)&0x7fffffff);work+=1
                acc3,acc4,key=cache[leaves];b=np.empty((8,5),dtype=np.uint8);b[0:2]=self.base[leaves[0],0:2];b[2]=(self.base[leaves[-1],2].astype(np.int64)+17)%256;b[3]=_fix_collision(acc3);b[4]=_fix_collision(acc4);b[5:]=0
                tail.append((len(rows),key%enc.vocab_size));rows.append(b);valid.append(token)
            # Same hashed native tail, batched read-only; exact canonical
            # address equality rather than any assumed numerical equivalence.
            with torch.no_grad():
                for j in range(0,len(tail),128):
                    chunk=tail[j:j+128];sd=enc.hashed_sdr.encode_tokens(torch.tensor([k for _,k in chunk],dtype=torch.long),learn=False)
                    for m in range(5,8):
                        idx=sd[:,m*256:(m+1)*256].topk(5,dim=-1).indices.detach().cpu().numpy()
                        for i,(r,_)in enumerate(chunk):rows[r][m]=idx[i]
            if generation(enc)!=self._generation or not torch.equal(rng,torch.random.get_rng_state()):raise ValueError('source encoder changed during compile')
            B=h._canonical_bins(np.asarray(rows,dtype=np.int64).reshape(-1,8,5));coords=h.encode(B,dtype=np.float32);B=np.frombuffer(B.tobytes(),dtype=B.dtype).reshape(B.shape);coords=np.frombuffer(coords.tobytes(),dtype=coords.dtype).reshape(coords.shape)
            return h.NativeMicrozoneTable(tuple(valid),B,coords),dict(prefix_updates=work,naive_updates=naive,hashed_tail_rows=len(tail))
