"""Layered exact byte repair of authenticated numeric blocks, then geometry.
All parity/hash and reconstructed measurements are source-free. Not runtime.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.compact_hybrid import decode
from ..hkb.hybrid_erasure_codec import parity_matrix,_mod_solve
from .parity import PageDescriptor,digest,group_tag,pack9,counts_for
from .structured import seekable,recover_prefix,numeric_words,geometry_predict,pack_words

@dataclass(frozen=True)
class LayerHeader:
    tag:str;length:int;prefix:int;count:int;word:int;block_words:int;anchor_r:int;counts:tuple
    prefix_hash:str;anchor_hash:str;block_hash:str;parity_hash:str;budget:int;seal:str
    _validated:str=field(default='',init=False,repr=False,compare=False)
    def wire(self):return ['hkb.compact-layered-repair.v1',self.tag,self.length,self.prefix,self.count,self.word,self.block_words,self.anchor_r,self.counts,self.prefix_hash,self.anchor_hash,self.block_hash,self.parity_hash,self.budget]
    @property
    def blocks(self):return (self.count+self.block_words-1)//self.block_words
    def block_lengths(self):return tuple((min(i+self.block_words,self.count)-i)*self.word for i in range(0,self.count,self.block_words))
    def extra_bytes(self):return len(encode(self.wire()))+64+32*self.blocks+(9*self.anchor_r+7)//8+(9*sum(self.counts)+7)//8
    def intact(self):
        try:return self._validated==self.seal==digest(encode(self.wire()))and self.length==self.prefix+self.count*self.word and self.word in (2,4,8)and len(self.counts)==self.blocks and all(type(r)is int and 0<=r<=256-n for n,r in zip(self.block_lengths(),self.counts,strict=True))and self.extra_bytes()<=self.budget
        except (ValueError,TypeError,AttributeError):return False

def enroll(d,payload,budget):
    require(type(d)is PageDescriptor and d.exact(payload)and d.geo in ('hybrid','bound'),'layer source');layout=seekable(d,payload);require(layout is not None,'unsupported seekable codec');prefix,count,word=layout;block=max(1,192//word);lengths=tuple((min(i+block,count)-i)*word for i in range(0,count,block));tag=group_tag((d,));r=min(8,256-prefix)if prefix else 0;total=min(sum(256-n for n in lengths),budget*8//9)
    while True:
        counts=counts_for(lengths,total);h=LayerHeader(tag,len(payload),prefix,count,word,block,r,counts,'0'*64,'0'*64,'0'*64,'0'*64,budget,'0'*64)
        if h.extra_bytes()<=budget:break
        if total:total=max(0,total-max(1,(h.extra_bytes()-budget)*8//9))
        elif r:r-=1
        else:raise ValueError('layer metadata budget')
    anchor=np.frombuffer(payload[:prefix],np.uint8).astype(np.int64);ap=pack9(parity_matrix(prefix,r)@anchor%257)if prefix else b'';body=payload[prefix:];hs=[];pars=[];pos=0
    for n,k in zip(lengths,counts):
        part=body[pos:pos+n];pos+=n;hs.append(sha256(part).digest());pars.append(parity_matrix(n,k)@np.frombuffer(part,np.uint8).astype(np.int64)%257)
    hashes=b''.join(hs);bp=pack9(np.concatenate(pars));h=LayerHeader(tag,len(payload),prefix,count,word,block,r,counts,digest(payload[:prefix]),digest(ap),digest(hashes),digest(bp),budget,'');h=LayerHeader(*h.wire()[1:],digest(encode(h.wire())));object.__setattr__(h,'_validated',h.seal);require(h.intact(),'layer seal');return h,ap,hashes,bp

def repair(d,h,damaged,missing,anchor_symbols,block_hashes,block_symbols):
    """Use exactly repaired+hashed blocks; discard insufficient parity blocks.
    Any unmarked corruption in a used block refuses. Remaining numeric blocks
    proposed from authenticated geometry, exact original seal if possible.
    """
    try:
        if not(type(d)is PageDescriptor and type(h)is LayerHeader and h.intact()and group_tag((d,))==h.tag and type(damaged)is bytes and len(damaged)==h.length and type(missing)is tuple and len(set(missing))==len(missing)and all(type(i)is int and 0<=i<h.length for i in missing)and type(block_hashes)is bytes and digest(block_hashes)==h.block_hash and len(block_hashes)==h.blocks*32 and type(block_symbols)is np.ndarray and block_symbols.shape==(sum(h.counts),)and block_symbols.dtype.kind in'iu'and np.all((-1<=block_symbols)&(block_symbols<=256))):return 'invalid_packet',None,{}
        erased=np.zeros(h.length,dtype=bool);erased[list(missing)]=True;prefix=recover_prefix(h,damaged,erased,anchor_symbols)
        if prefix is None:return 'ordinal_or_prefix_refused',None,{}
        body=bytearray(damaged[h.prefix:]);live=np.ones(h.count,dtype=bool);off=0;poff=0;repaired=0;discarded=0;parity_rebuilt=[]
        for bi,(n,r)in enumerate(zip(h.block_lengths(),h.counts)):
            part=np.frombuffer(bytes(body[off:off+n]),np.uint8).astype(np.int64);lost=erased[h.prefix+off:h.prefix+off+n];p=block_symbols[poff:poff+r].astype(np.int64);poff+=r;known=p>=0;mat=parity_matrix(n,r)
            if lost.any():
                rhs=(p[known]-mat[known][:,~lost]@part[~lost])%257;sol=_mod_solve(mat[known][:,lost],rhs)
                if sol is None or np.any(sol>255):
                    live[off//h.word:(off+n)//h.word]=False;off+=n;discarded+=1;continue
                part[lost]=sol;repaired+=1
            pred=mat@part%257;raw=part.astype(np.uint8).tobytes()
            if np.any(pred[known]!=p[known])or sha256(raw).digest()!=block_hashes[32*bi:32*(bi+1)]:return 'unmarked_corruption',None,dict(repaired_blocks=repaired,discarded_blocks=discarded)
            body[off:off+n]=raw;off+=n;parity_rebuilt.append(pred)
        stats=dict(repaired_blocks=repaired,discarded_blocks=discarded)
        if live.all():
            candidate=prefix+bytes(body)
            if digest(pack9(np.concatenate(parity_rebuilt)))!=h.parity_hash:return 'parity_seal_mismatch',None,stats
            return ('exact_repaired',candidate,stats)if d.exact(candidate)else('original_seal_mismatch',None,stats)
        signal=numeric_words(d,h,prefix,bytes(body));pred=geometry_predict(d,signal,live)
        if pred is None:return 'interference',None,stats
        packed=pack_words(d,h,pred)
        if packed is None:return 'quantization_refused',None,stats
        for i in np.flatnonzero(~live):body[i*h.word:(i+1)*h.word]=packed[i*h.word:(i+1)*h.word]
        payload=prefix+bytes(body)
        if d.exact(payload):return 'exact_repaired',payload,stats
        fields=decode(d.slots,d.width,d.seed,d.geo,d.mode,payload)
        return ('semantic_proposal',payload,stats)if fields is not None else('interference',None,stats)
    except (ValueError,TypeError,AttributeError,OverflowError,IndexError,np.linalg.LinAlgError):return 'invalid_packet',None,{}
