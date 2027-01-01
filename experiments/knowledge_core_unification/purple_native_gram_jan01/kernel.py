"""Explicit optional native integer Gram, exact independent Python envelope.
Caller owns bounded arrays; no source values, float math or cache of Gram.
"""
import ctypes,os
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout
from ..purple_incremental_factor_jan01.factor import overlap
from ..purple_derived_gram_jan01.gram import check,reconstruct,Proof
_LIB=None;_META={};SENTINEL=np.iinfo(np.int64).min

def load():
    global _LIB
    if _LIB is None:
        t=perf_counter_ns();p=os.environ.get('PURPLE_GRAM_LIB');require(type(p)is str and Path(p).is_file(),'explicit trusted native Gram library required');d=ctypes.CDLL(p);d.purple_gram.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*3+[ctypes.c_void_p]*3;d.purple_gram.restype=ctypes.c_int;_LIB=d;_META.update(load_ns=perf_counter_ns()-t,library_bytes=Path(p).stat().st_size,library_sha256=sha256(Path(p).read_bytes()).hexdigest())
    return _LIB
def status():return dict(_META)
class Kernel:
    def __init__(self,l):
        require(type(l)is Layout and l.width in(256,512)and 0<l.r<=l.width and 0<len(l.keys)<=16,'bounded canonical native Gram layout');self.l=l;self.lib=load();self.signs=np.ascontiguousarray(l.signs(),dtype=np.int8);aa=[];bb=[];sizes=[]
        for c in l.cols():
            require(len(set(c))==len(c),'distinct exact slot columns');c=c.reshape(-1,3);aa.extend(c[:,:2].ravel());bb.extend(np.repeat(c[:,2],2));sizes.append(2*len(c))
        self.a=np.array(aa,dtype=np.int32);self.b=np.array(bb,dtype=np.int32);self.offsets=np.array([0,*np.cumsum(sizes)],dtype=np.int32);self.scratch=np.empty(l.width,dtype=np.int32);require(len(self.a)==len(self.b)==l.r and self.signs.shape==(len(l.keys),l.width)and self.offsets.shape==(len(l.keys)+1,)and self.offsets[-1]==l.r,'exact native projected shape')
    def work(self):return self.signs.nbytes+self.a.nbytes+self.b.nbytes+self.offsets.nbytes+self.scratch.nbytes+8*self.l.r*self.l.r+self.l.r+65536
    def fill(self,G,mask):
        l=self.l;require(type(G)is np.ndarray and G.dtype==np.int64 and G.shape==(l.r,l.r)and G.flags.c_contiguous and type(mask)is np.ndarray and mask.dtype==np.uint8 and mask.shape==(l.r,)and mask.flags.c_contiguous and np.all(mask<=1),'bounded native Gram buffers');n=ctypes.c_int64(0);p=ctypes.c_int32(0);code=self.lib.purple_gram(G.ctypes.data,self.signs.ctypes.data,self.offsets.ctypes.data,self.a.ctypes.data,self.b.ctypes.data,mask.ctypes.data,len(l.keys),l.width,l.r,self.scratch.ctypes.data,ctypes.addressof(n),ctypes.addressof(p));require(code==0,'native exact integer Gram refused');expected=l.r*l.r-(l.r-int(mask.sum()))**2;require(n.value==expected and not np.any(G==SENTINEL),'complete exact native changed words');check(G,l);return dict(changed_words=n.value,pair_calls=p.value,native_work=self.work())

def full_native(l):
    t=perf_counter_ns();k=Kernel(l);G=np.full((l.r,l.r),SENTINEL,dtype=np.int64);info=k.fill(G,np.ones(l.r,dtype=np.uint8));info['native_ns']=perf_counter_ns()-t;return G,info

def derived_native(f,b,z,new,match):
    require(type(z)is Proof and match==overlap(f.layout,new,32),'exact shared projected identity');a,labels,common,rem,add=match;t=perf_counter_ns();old=reconstruct(f,b,z);reconstruct_ns=perf_counter_ns()-t;t=perf_counter_ns();am={v:i for i,v in enumerate(a)};bm={v:i for i,v in enumerate(labels)};oi=tuple(am[x]for x in common);ni=tuple(bm[x]for x in common);G=np.full((new.r,new.r),SENTINEL,dtype=np.int64);G[np.ix_(ni,ni)]=old[np.ix_(oi,oi)]
    if add:
        mask=np.zeros(new.r,dtype=np.uint8);mask[list(add)]=1;k=Kernel(new);info=k.fill(G,mask)
    else:
        require(not np.any(G==SENTINEL),'complete reused native principal block');check(G,new);info=dict(changed_words=0,pair_calls=0,native_work=8*new.r**2+65536)
    info.update(reconstruct_ns=reconstruct_ns,cross_ns=perf_counter_ns()-t,reused_words=len(common)**2,removed=len(rem),added=len(add));return G,info
