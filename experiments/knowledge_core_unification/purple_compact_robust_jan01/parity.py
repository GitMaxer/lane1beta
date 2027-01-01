"""Exact byte/word erasure code over actual compact payload, no source reader.
GF(257) Cauchy stripes; original page seal and sidecar hash mandatory.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.compact_hybrid import CompactPage,_wire
from ..hkb.hybrid_erasure_codec import parity_matrix,_mod_solve

def digest(x):return sha256(x).hexdigest()
@dataclass(frozen=True)
class PageDescriptor:
    owner:object
    slots:tuple
    width:int
    seed:int
    geo:str
    mode:int
    length:int
    seal:str
    @classmethod
    def from_page(cls,p):
        require(type(p)is CompactPage and p._validated==p.seal==digest(_wire(p.owner,p.slots,p.width,p.seed,p.geo,p.mode,p.payload)),'unsealed compact page')
        return cls(p.owner,p.slots,p.width,p.seed,p.geo,p.mode,len(p.payload),p.seal)
    def wire(self):return (self.owner._owner.namespace,self.width,self.seed,self.geo,self.mode,self.length,self.seal,tuple((s.key,hex(s.mask),s.proof)for s in self.slots))
    def exact(self,payload):return type(payload)is bytes and len(payload)==self.length and digest(_wire(self.owner,self.slots,self.width,self.seed,self.geo,self.mode,payload))==self.seal
    def page(self,payload,*,exact=True,mode=None):
        md=self.mode if mode is None else mode
        require(type(payload)is bytes and ((md==self.mode and self.exact(payload)) if exact else True),'original page seal mismatch')
        seal=self.seal if exact else digest(_wire(self.owner,self.slots,self.width,self.seed,self.geo,md,payload));p=CompactPage(self.owner,self.slots,self.width,self.seed,self.geo,md,payload,seal);object.__setattr__(p,'_validated',seal);return p

def group_tag(ds):return digest(encode([d.wire()for d in ds]))
def pack9(x):
    a=np.asarray(x,dtype=np.int64);require(np.all((a>=0)&(a<=256)),'GF symbols');return np.packbits(((a[:,None]>>np.arange(9))&1).astype(np.uint8).ravel(),bitorder='little').tobytes()
def unpack9(raw,n):
    if type(raw)is not bytes or len(raw)!=(9*n+7)//8:return None
    bits=np.unpackbits(np.frombuffer(raw,np.uint8),bitorder='little');
    if bits[9*n:].any():return None
    a=bits[:9*n].reshape(-1,9)@ (1<<np.arange(9));return a.astype(np.int64)if np.all(a<=256)else None

def stripes(length,lanes,order):
    require(type(length)is int and length>0 and type(lanes)is int and 1<=lanes<=length and order in (0,1),'stripe layout')
    if order==1:return tuple(np.arange(i,length,lanes,dtype=np.int64)for i in range(lanes))
    return tuple(np.asarray(x,dtype=np.int64)for x in np.array_split(np.arange(length),lanes))

def counts_for(lengths,total):
    # Deterministic near-proportional allocation; all GF domains <=256 points.
    capacity=[256-n for n in lengths];total=min(total,sum(capacity));out=[0]*len(lengths)
    for _ in range(total):
        i=min((i for i in range(len(lengths))if out[i]<capacity[i]),key=lambda i:(out[i]/lengths[i],i));out[i]+=1
    return tuple(out)

@dataclass(frozen=True)
class ParityHeader:
    length:int
    lanes:int
    order:int
    counts:tuple
    tag:str
    parity_hash:str
    budget:int
    seal:str
    _validated:str=field(default='',init=False,repr=False,compare=False)
    def wire(self):return ['hkb.compact-erasure.gf257.v1',self.length,self.lanes,self.order,self.counts,self.tag,self.parity_hash,self.budget]
    def intact(self):
        try:return self._validated==self.seal==digest(encode(self.wire())) and type(self.counts)is tuple and len(self.counts)==self.lanes and all(type(r)is int and 0<=r<=256-len(idx)for r,idx in zip(self.counts,stripes(self.length,self.lanes,self.order),strict=True)) and self.extra_bytes()<=self.budget
        except (ValueError,TypeError,AttributeError):return False
    def extra_bytes(self):return len(encode(self.wire()))+64+(9*sum(self.counts)+7)//8

def enroll(ds,payload,budget,order=1):
    require(type(ds)is tuple and bool(ds)and all(type(d)is PageDescriptor for d in ds)and type(payload)is bytes and len(payload)==sum(d.length for d in ds)and type(budget)is int and budget>=0,'typed parity enrollment')
    off=0
    for d in ds:require(d.exact(payload[off:off+d.length]),'parity from exact original only');off+=d.length
    length=len(payload);lanes=min(length,max((length+191)//192,(length+budget*8//9+255)//256));idx=stripes(length,lanes,order);lengths=[len(x)for x in idx];tag=group_tag(ds);total=min(sum(256-n for n in lengths),budget*8//9)
    # Actual wire including 64-char seal and 9-bit parity; budget is exact cap.
    while total>=0:
        counts=counts_for(lengths,total);h=ParityHeader(length,lanes,order,counts,tag,'0'*64,budget,'0'*64)
        if h.extra_bytes()<=budget:break
        total-=max(1,(h.extra_bytes()-budget)*8//9)
    require(total>=0,'parity metadata budget');data=np.frombuffer(payload,np.uint8).astype(np.int64);symbols=np.concatenate([parity_matrix(len(i),r)@data[i]%257 for i,r in zip(idx,counts)]) if sum(counts)else np.empty(0,np.int64);raw=pack9(symbols);h=ParityHeader(length,lanes,order,counts,tag,digest(raw),budget,'');seal=digest(encode(h.wire()));h=ParityHeader(length,lanes,order,counts,tag,digest(raw),budget,seal);object.__setattr__(h,'_validated',seal);require(h.intact(),'parity enrollment seal');return h,raw

def repair(ds,h,damaged,missing,parity_symbols):
    """Pure repair. Damaged byte values at marked positions are ignored.
    parity_symbols uses -1 for marked 9-bit symbol erasure; no raw source.
    Exact original payload seals and parity hash required before return.
    """
    try:
        if not(type(ds)is tuple and all(type(d)is PageDescriptor for d in ds)and type(h)is ParityHeader and h.intact()and group_tag(ds)==h.tag and type(damaged)is bytes and len(damaged)==h.length and type(missing)is tuple and len(set(missing))==len(missing)and all(type(i)is int and 0<=i<h.length for i in missing)and type(parity_symbols)is np.ndarray and parity_symbols.dtype.kind in'iu'and parity_symbols.shape==(sum(h.counts),)and np.all((-1<=parity_symbols)&(parity_symbols<=256))):return 'invalid_packet',None
        data=np.frombuffer(damaged,np.uint8).astype(np.int64);erased=np.zeros(h.length,dtype=bool);erased[list(missing)]=True;pos=0;rebuilt=[]
        for idx,r in zip(stripes(h.length,h.lanes,h.order),h.counts):
            mat=parity_matrix(len(idx),r);lost=erased[idx];p=parity_symbols[pos:pos+r].astype(np.int64);pos+=r;live=p>=0;block=data[idx].copy()
            if lost.any():
                rhs=(p[live]-mat[live][:,~lost]@block[~lost])%257;sol=_mod_solve(mat[live][:,lost],rhs)
                if sol is None or np.any(sol>255):return 'insufficient_parity',None
                block[lost]=sol;data[idx]=block
            predicted=mat@block%257
            if np.any(predicted[live]!=p[live]):return 'unmarked_corruption',None
            rebuilt.append(predicted)
        payload=data.astype(np.uint8).tobytes();off=0
        for d in ds:
            if not d.exact(payload[off:off+d.length]):return 'original_seal_mismatch',None
            off+=d.length
        if digest(pack9(np.concatenate(rebuilt)if rebuilt else np.empty(0,np.int64)))!=h.parity_hash:return 'parity_seal_mismatch',None
        return 'exact_repaired',payload
    except (ValueError,TypeError,AttributeError,OverflowError,IndexError):return 'invalid_packet',None
