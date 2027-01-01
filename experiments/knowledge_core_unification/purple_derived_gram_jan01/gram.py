"""Exact integer Gram reconstruction from immutable current factor and digest.
No retained Gram matrix or source numeric values; changed cross terms use
actual signed Walsh spectra and exact projected column identity.
"""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Factor,Layout,digest
from ..purple_incremental_factor_jan01.factor import Bounds,unpack,overlap

def check(G,l):
    require(type(G)is np.ndarray and G.dtype==np.int64 and G.shape==(l.r,l.r)and np.array_equal(G,G.T)and np.all(np.diag(G)==2*l.width)and np.max(np.abs(G),initial=0)<=4*l.width,'exact integer Gram envelope')
def gram_digest(G,l):
    check(G,l);return sha256(G.astype('<i2').tobytes()).digest()
def direct_gram(l):return np.kron(np.eye(l.n,dtype=np.int64),np.array([[2,1],[1,2]],dtype=np.int64))*l.width
@dataclass(frozen=True,slots=True)
class Proof:
    signature:str
    factor_pin:bytes
    bounds_seal:bytes
    gram_sha:bytes
    width:int
    rank:int
    kind:str
    parent:bytes
    seal:bytes
    def valid(self,f,b):
        return type(f)is Factor and type(b)is Bounds and b.valid(f)and self.signature==f.layout.signature and self.factor_pin==f.pin and self.bounds_seal==b.seal and self.width==f.layout.width and self.rank==f.layout.r and type(self.gram_sha)is bytes and len(self.gram_sha)==32 and self.kind in('full','derived')and type(self.parent)is bytes and len(self.parent)==(32 if self.kind=='derived'else 0)and self.seal==digest([self.signature,self.factor_pin.hex(),self.bounds_seal.hex(),self.gram_sha.hex(),self.width,self.rank,self.kind,self.parent.hex()])
def issue(f,b,G,kind='full',parent=b''):
    l=f.layout;h=gram_digest(G,l);z=Proof(l.signature,f.pin,b.seal,h,l.width,l.r,kind,parent,digest([l.signature,f.pin.hex(),b.seal.hex(),h.hex(),l.width,l.r,kind,parent.hex()]));require(z.valid(f,b),'exact bound Gram digest pin');return z

def reconstruct(f,b,z):
    require(type(z)is Proof and z.valid(f,b),'current immutable prior Gram proof');l=f.layout
    if f.direct:G=direct_gram(l)
    else:
        L=unpack(f);raw=(L@L.T)*l.width;rounded=np.rint(raw);require(np.isfinite(raw).all()and np.max(np.abs(raw-rounded),initial=0)<.25 and np.max(np.abs(rounded),initial=0)<=4*l.width,'bounded prior integer Gram reconstruction');G=rounded.astype(np.int64)
    # Rounded float agreement is NOT enough: exact previously issued
    # integer Gram digest independently authenticates all reconstructed words.
    require(gram_digest(G,l)==z.gram_sha,'prior exact integer Gram digest mismatch');return G

def derive(f,b,z,new,match,pairs):
    require(type(new)is Layout and match==overlap(f.layout,new,32),'exact shared projected column identity');a,labels,common,rem,add=match;t=perf_counter_ns();old=reconstruct(f,b,z);reconstruct_ns=perf_counter_ns()-t;t=perf_counter_ns();G=np.empty((new.r,new.r),dtype=np.int64);seen=np.zeros(G.shape,dtype=bool);am={v:i for i,v in enumerate(a)};bm={v:i for i,v in enumerate(labels)};oi=tuple(am[x]for x in common);ni=tuple(bm[x]for x in common);ix=np.ix_(ni,ni);G[ix]=old[np.ix_(oi,oi)];seen[ix]=True
    if not add:
        require(seen.all(),'omitted principal Gram coordinates');check(G,new);return G,dict(reconstruct_ns=reconstruct_ns,cross_ns=perf_counter_ns()-t,reused_words=len(common)**2,changed_words=0,pair_calls=0,removed=len(rem),added=0)
    signs=new.signs();columns=new.cols();reduced=[];sizes=[]
    for c in columns:
        c=c.reshape(-1,3);reduced.append((c[:,:2].ravel(),np.repeat(c[:,2],2)));sizes.append(2*len(c))
    offsets=np.cumsum([0,*sizes]);cross=0;pair_calls=0
    for i,(aa,bb)in enumerate(reduced):
        i0,i1=offsets[i:i+2];rows=np.array([k for k in add if i0<=k<i1],dtype=np.int64)
        if not len(rows):continue
        loc=rows-i0;u=aa[loc];v=bb[loc]
        for j,(c,d)in enumerate(reduced):
            j0,j1=offsets[j:j+2];jr=np.arange(j0,j1);sp=pairs.get(new,i,j,signs).astype(np.int64);pair_calls+=1;block=sp[np.bitwise_xor.outer(u,c)]-sp[np.bitwise_xor.outer(u,d)]-sp[np.bitwise_xor.outer(v,c)]+sp[np.bitwise_xor.outer(v,d)]
            ix=np.ix_(rows,jr);prior=seen[ix];require(not prior.any()or np.array_equal(G[ix][prior],block[prior]),'independent symmetric cross overlap mismatch');cross+=int((~prior).sum());G[ix]=block;seen[ix]=True;ix2=np.ix_(jr,rows);prior=seen[ix2];require(not prior.any()or np.array_equal(G[ix2][prior],block.T[prior]),'independent transpose cross mismatch');cross+=int((~prior).sum());G[ix2]=block.T;seen[ix2]=True
    require(seen.all()and cross==new.r**2-len(common)**2,'omitted changed Gram coordinates');check(G,new);return G,dict(reconstruct_ns=reconstruct_ns,cross_ns=perf_counter_ns()-t,reused_words=len(common)**2,changed_words=cross,pair_calls=pair_calls,removed=len(rem),added=len(add))
