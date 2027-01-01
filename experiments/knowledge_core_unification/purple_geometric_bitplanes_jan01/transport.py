"""Detached exact numeric transport envelope, not actual issuance authority.
Original page seal revalidated on byte-exact reconstruction, no source/x data.
"""
from dataclasses import dataclass
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_shared_basis_jan01.codec import Page,LATTICE,lattice_pack,shape
from ..purple_integer_residual_jan01.decoder import Layout,Q
from ..purple_vector_lattice_jan01.decode import words
from . import bitpack,parity
@dataclass(frozen=True,slots=True)
class Envelope:
    slots:tuple
    width:int
    mode:int
    meta:bytes
    seal:str
    payload_bytes:int
    @classmethod
    def from_page(cls,p,policy,d):
        require(type(p)is Page and p.valid(policy,d),'current authenticated page envelope');return cls(p.slots,p.width,p.mode,p.meta,p.seal,len(p.payload))
    def meta_page(self):return Page(self.slots,self.width,self.mode,self.meta,b'',self.seal)
    def lattice(self,policy):
        require(self.mode==LATTICE and policy.lattice_bits==40,'explicit current exact lattice mode')
        _,_,bits=self.meta_page().metadata(policy);n=sum(bits);require(n>0,'active lattice words');return n
    def layout(self,policy):
        require(policy.carrier=='geo'and self.mode==LATTICE,'exact geometric envelope');_,_,bits=self.meta_page().metadata(policy);return Layout.from_slots(shape(self.slots,bits),self.width,policy.seed)
    def restore(self,kind,packet,policy,d):
        require(type(packet)is bytes and kind in('original','generic','geo2','geo3','outer2','outer3'),'explicit numeric transport kind')
        if kind=='original':payload=packet
        else:
            n=self.lattice(policy);geo=policy.carrier=='geo';size=self.width if geo else 2*n
            if kind=='generic':y=bitpack.unpack(packet)
            else:
                require(geo and packet[3]==int(kind[-1]),'exact geometric transport kind');y=parity.decode_outer(self.layout(policy),packet)if kind.startswith('outer')else parity.decode(self.layout(policy),packet)
            lim=2*n*Q if geo else Q;require(y.shape==(size,)and np.all(y>=-lim)and np.all(y<=lim),'exact original lattice word bounds')
            scale=np.sqrt(self.width)if geo else 1.;payload=lattice_pack(y.astype(float)/(scale*Q),scale,40);require(payload is not None,'exact original canonical lattice payload')
        require(len(payload)==self.payload_bytes,'original exact payload length');p=Page(self.slots,self.width,self.mode,self.meta,payload,self.seal);require(p.valid(policy,d),'original authenticated page seal mismatch');return p

def candidates(p,policy,d):
    e=Envelope.from_page(p,policy,d);out={'original':p.payload};meta={};times={}
    if p.mode!=LATTICE:return e,out,meta,times
    n=e.lattice(policy);geo=policy.carrier=='geo';size=p.width if geo else 2*n;lim=2*n*Q if geo else Q;y=words(p.payload,size);require(np.all(y>=-lim)and np.all(y<=lim),'current lattice spectrum word bounds')
    t=perf_counter_ns();out['generic']=bitpack.pack(y);times['generic']=perf_counter_ns()-t
    if geo:
        l=e.layout(policy)
        for k in (2,3):
            t=perf_counter_ns()
            try:out['geo'+str(k)],meta['geo'+str(k)]=parity.encode(l,y,k)
            except ValueError as exc:meta['geo'+str(k)]=dict(refused=str(exc))
            times['geo'+str(k)]=perf_counter_ns()-t
            if 'geo'+str(k) in out:
                q=perf_counter_ns();out['outer'+str(k)]=parity.outer_from_standalone(out['geo'+str(k)]);times['outer'+str(k)]=times['geo'+str(k)]+perf_counter_ns()-q;meta['outer'+str(k)]=dict(meta['geo'+str(k)],descriptor_bytes=meta['geo'+str(k)]['descriptor_bytes']-32,binding='original authenticated Page seal')
    # Original page's exact compressed bytes may be zlib version dependent.
    # Refuse alternative if exact original seal/byte reconstruction fails.
    for kind in tuple(out):
        if kind=='original':continue
        try:require(e.restore(kind,out[kind],policy,d)==p,'byte-exact original Page parity')
        except (ValueError,TypeError,AttributeError,IndexError,OverflowError):meta[kind]=dict(meta.get(kind,{}),refused='original exact Page reconstruction refused');out.pop(kind)
    return e,out,meta,times
