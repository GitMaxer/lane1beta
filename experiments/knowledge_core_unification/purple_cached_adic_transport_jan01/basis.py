"""Bounded immutable geometry-only modular decoding plan.

Never stores y, decoded facts, source values or a second M. Full current
spectrum proof remains independent of this candidate-only cache.
"""
from collections import Counter,OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns
from threading import get_ident
from sys import getsizeof
import numpy as np
import zlib
from ..hkb.contract import require
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_adic_bitplanes_jan01 import adic
from ..purple_direct_transport_jan01.bitset import array
from ..purple_geometric_bitplanes_jan01.bitpack import pack,unpack,MAX
def plan_pin(layout_pin,w,k,ranks,raw):
    return sha256(layout_pin+bytes([w//256,k])+np.array(ranks,dtype='<u2').tobytes()+sha256(raw).digest()).digest()
@dataclass(frozen=True,slots=True)
class Plan:
    layout_pin:bytes
    w:int
    k:int
    ranks:tuple
    raw:bytes
    pin:bytes
    def intact(self,l,k):
        return self.layout_pin==l.pin()and self.w==l.width and self.k==k and type(self.ranks)is tuple and len(self.ranks)==k and all(type(r)is int and 0<=r<=l.r for r in self.ranks)and type(self.raw)is bytes and len(self.raw)==sum(r*(k-i)*(l.width//8)for i,r in enumerate(self.ranks))and self.pin==plan_pin(self.layout_pin,self.w,self.k,self.ranks,self.raw)
@dataclass(frozen=True,slots=True)
class CompressedPlan:
    layout_pin:bytes
    w:int
    k:int
    ranks:tuple
    raw_length:int
    raw_pin:bytes
    data:bytes
    pin:bytes
    @classmethod
    def from_plan(cls,p):
        data=zlib.compress(p.raw,1);pin=sha256(p.pin+len(p.raw).to_bytes(4,'little')+sha256(data).digest()).digest()
        return cls(p.layout_pin,p.w,p.k,p.ranks,len(p.raw),p.pin,data,pin)
    def unpack(self,l,k):
        require(self.layout_pin==l.pin() and self.w==l.width and self.k==k and type(self.ranks)is tuple and len(self.ranks)==k and all(type(r)is int and 0<=r<=l.r for r in self.ranks)and type(self.raw_pin)is bytes and len(self.raw_pin)==32 and type(self.pin)is bytes and len(self.pin)==32 and type(self.raw_length)is int and self.raw_length==sum(r*(k-i)*(l.width//8)for i,r in enumerate(self.ranks))and 0<self.raw_length<=l.r*k*(k+1)//2*l.width//8 and type(self.data)is bytes and 0<len(self.data)<=self.raw_length+1024 and self.pin==sha256(self.raw_pin+self.raw_length.to_bytes(4,'little')+sha256(self.data).digest()).digest(),'pinned bounded compressed geometry plan')
        try:z=zlib.decompressobj();raw=z.decompress(self.data,self.raw_length+1)
        except zlib.error as exc:raise ValueError('malformed geometry plan')from exc
        require(z.eof and not z.unused_data and not z.unconsumed_tail and len(raw)==self.raw_length,'bounded exact plan decompression')
        p=Plan(self.layout_pin,self.w,self.k,self.ranks,raw,self.raw_pin);require(p.intact(l,k),'independent original plan digest');return p
def compile(l,k):
    require(k in adic.PLANES,'bounded fixed modular image planes')
    g=adic.generators(l,k);mask=(1<<l.width)-1;nr=l.width//8;ranks=[];raw=bytearray()
    for i in range(k):
        p,_,g=adic.step(g,mask);ranks.append(len(p))
        for col in p:
            for v in col:raw.extend(v.to_bytes(nr,'little'))
    r=tuple(ranks);data=bytes(raw);pin=l.pin();z=Plan(pin,l.width,k,r,data,plan_pin(pin,l.width,k,r,data));require(z.intact(l,k),'exact modular plan construction');return z
def decode_residue(plan,l,descriptor):
    require(type(plan)is Plan and plan.intact(l,plan.k),'pinned immutable modular geometry')
    k=plan.k;w=plan.w;mask=(1<<w)-1;nb=w//8;offset=0;pos=0;out=(0,)*k;require(type(descriptor)is bytes and len(descriptor)<=(l.r*k+7)//8,'bounded modular descriptor')
    bits=int.from_bytes(descriptor,'little');mv=memoryview(plan.raw)
    for i,r in enumerate(plan.ranks):
        planes=k-i;length=planes*nb;co=(bits>>offset)&((1<<r)-1);offset+=r;value=(0,)*planes
        while co:
            bit=co&-co;j=bit.bit_length()-1;start=pos+j*length
            a=tuple(int.from_bytes(mv[start+a*nb:start+(a+1)*nb],'little')for a in range(planes))
            value=adic.adds(value,a,mask);co^=bit
        out=adic.adds(out,(0,)*i+value,mask);pos+=r*length
    require(pos==len(plan.raw)and len(descriptor)==(offset+7)//8 and bits>>offset==0,'canonical complete modular descriptor')
    z=np.zeros(w,dtype=np.int64)
    for i,v in enumerate(out):z+=array(v,w).astype(np.int64)<<i
    return z
def decode(l,p,cache=None):
    if cache is None:return adic.decode(l,p)
    require(type(cache)is Cache and type(p)is bytes and 6<len(p)<=131072 and p[:3]==adic.MAGIC and p[3]==8,'fixed authenticated exact modular packet')
    k=p[3];n=int.from_bytes(p[4:6],'little');require(n<=(l.r*k+7)//8 and 6+n<len(p),'bounded image descriptor header')
    z=decode_residue(cache.get(l,k),l,p[6:6+n]);q=unpack(p[6+n:]);div=1<<(k+1)
    require(q.shape==(l.width,)and np.all(q>=-(MAX//2//div))and np.all(q<=MAX//2//div),'bounded quotient spectrum')
    y=q*div+2*z;require(np.all(y>=-MAX//2)and np.all(y<=MAX//2),'exact reconstructed spectrum range');return y
def encode_fixed(l,y):
    # Frozen W47 dev policy; no additional tested candidate widths.
    (b,r)=adic.image_encode(l,y,8)[8];return adic.MAGIC+b'\x08'+len(b).to_bytes(2,'little')+b+pack(y//512)
def work_bound(l,k):
    # W47 basis derivation plus both bytearray/bytes compilation buffers,
    # temporary selected-generator list, conservative allocation reserve.
    max_raw=l.r*k*(k+1)//2*l.width//8
    return adic.work_bound(l,k)+3*max_raw+(512<<10)
class Cache:
    """Exclusive bounded geometry-only LRU, separately reserved from factor pool."""
    def __init__(self,budget,work,streak=2,storage="packed"):
        require(type(budget)is int and budget>=32<<10 and type(work)is int and work>0 and streak in(1,2)and storage in('packed','zlib'),'fixed modular cache')
        self.budget=self._cap=budget;self.work=work;self.streak=self._streak=streak;self.storage=self._storage=storage;self.entries=OrderedDict();self.demand=OrderedDict();self.charges={};self.payload=0;self.stats=Counter();self.seq=0;self.opened=False;self.retired=False;self.thread=None
        require(self.actual()<=self.budget,'modular metadata capacity')
    def actual(self):return heap(self)
    def charged(self):
        # Conservatively double-charge individual entry subgraphs, account
        # metadata exactly and reserve growth for bounded demand changes.
        return 8192+self.payload+getsizeof(self.entries)+getsizeof(self.charges)+heap(self.demand)+heap(self.stats)
    def cost(self,k,v):return heap((k,v))+256
    def guard(self):
        if not self.opened or self.retired or self.thread!=get_ident()or self.budget!=self._cap or self.streak!=self._streak or self.storage!=self._storage:
            self.retired=True;raise ValueError('closed/uncontrolled modular cache capability')
    def audit(self):
        self.guard();require(set(self.entries)==set(self.charges)and self.payload==sum(self.charges.values())and all(type(v)in(Plan,CompressedPlan)and self.charges[k]>=self.cost(k,v)for k,v in self.entries.items()),'modular ledger divergence')
        a=self.actual();ch=self.charged();self.stats['actual_peak']=max(self.stats['actual_peak'],a);self.stats['charged_peak']=max(self.stats['charged_peak'],ch)
        if a>ch or ch>self._cap:self.retired=True;raise ValueError('modular exact retained cap')
        return a
    def begin(self):
        require(not self.opened and not self.retired,'exclusive modular capability');self.opened=True;self.thread=get_ident()
        try:self.audit()
        except Exception:self.retired=True;self.opened=False;raise
    def end(self):
        try:self.audit()
        except Exception:self.retired=True;raise
        finally:self.opened=False
    def evict(self):
        k,v=self.entries.popitem(last=False);self.payload-=self.charges.pop(k);self.stats['evictions']+=1
    def store(self,k,v):
        cost=self.cost(k,v);growth=4096+2*(getsizeof(self.entries)+getsizeof(self.charges))
        while self.entries and self.charged()+cost+growth>self._cap:self.evict()
        if self.charged()+cost+growth>self._cap:self.stats['uncached_budget']+=1;return
        self.entries[k]=v;self.charges[k]=cost;self.payload+=cost
        if self.charged()>self._cap:
            self.entries.pop(k);self.payload-=self.charges.pop(k);self.retired=True;raise ValueError('modular post-insert cap')
        self.stats['insertions']+=1
    def get(self,l,k):
        self.guard();require(k==8 and work_bound(l,k)<=self.work,'frozen modular cache width/work');key=l.pin();self.seq+=1;z=self.entries.get(key)
        if z is not None:
            require(type(z)in(Plan,CompressedPlan),'typed exact modular basis');self.entries.move_to_end(key);self.stats['hits']+=1
            if type(z)is CompressedPlan:
                t=perf_counter_ns();p=z.unpack(l,k);self.stats['decompress_ns']+=perf_counter_ns()-t;return p
            require(z.intact(l,k),'exact cached modular basis pin');return z
        self.stats['misses']+=1;old=self.demand.pop(key,None);ct=old[0]+1 if old is not None and self.seq-old[1]<=8 else 1;self.demand[key]=(ct,self.seq)
        while len(self.demand)>16:self.demand.popitem(last=False)
        # Clear demand before excess; do not expand beyond fixed reserve.
        while self.demand and self.charged()>self._cap:self.demand.popitem(last=False)
        need=work_bound(l,k);require(need<=self.work,'bounded modular basis compilation');self.stats['work_peak']=max(self.stats['work_peak'],need);t=perf_counter_ns();z=compile(l,k);self.stats['compile_ns']+=perf_counter_ns()-t;self.stats['builds']+=1
        if ct>=self.streak:
            if self.storage=='zlib':
                t=perf_counter_ns();q=CompressedPlan.from_plan(z);self.stats['compress_ns']+=perf_counter_ns()-t;self.store(key,q if len(q.data)<len(z.raw) else z)
            else:self.store(key,z)
        else:self.stats['cold_ephemeral']+=1
        return z
    def cold(self):
        self.begin()
        try:self.entries.clear();self.charges.clear();self.payload=0;self.demand.clear()
        finally:self.end()
    def accounting(self):
        a=self.actual();ch=self.charged();require(a<=ch<=self._cap and not self.retired,'independent modular retained cap');return dict(self.stats,budget=self.budget,charged=ch,actual_aux_heap=a,plan_payload=sum(len(z.raw)if type(z)is Plan else len(z.data)for z in self.entries.values()),storage=self.storage,entries=len(self.entries),demand=len(self.demand))
