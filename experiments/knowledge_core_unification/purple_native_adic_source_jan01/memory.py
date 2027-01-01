"""Fixed detached transport M. Each page retains ONLY one packet:
original, strong generic, or authenticated geometric outer mod8.
Original Page is reconstructed transiently and seal-verified on decode.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from types import MappingProxyType
from time import perf_counter_ns
from collections import Counter
import struct,json
from ..hkb.superposition import Slot
import numpy as np
from ..hkb.contract import require,encode as wire_encode
from ..hkb.compact_hybrid import RAW,MODES
from ..purple_shared_basis_jan01.codec import (Page,Policy,LATTICE,valid_slot,valid_dictionary,unpack_meta,refs,m_header,digest)
from ..purple_vector_lattice_jan01.decode import words,checked
from ..purple_integer_residual_jan01.decoder import Q
from ..purple_geometric_bitplanes_jan01.transport import Envelope
from ..purple_geometric_bitplanes_jan01 import bitpack,parity
from . import direct,encoder,restore as source_restore
from ..purple_cached_adic_transport_jan01 import basis
VERSION=b'PURPLE-TM-V3\x00\x00\x00\x00'
KINDS={'original':0,'generic':1,'outer3':2,'adic8':3}

@dataclass(frozen=True,slots=True)
class TransportPage:
    slots:tuple
    width:int
    mode:int
    meta:bytes
    seal:str
    original_bytes:int
    kind:str
    packet:bytes
    pin:str
    proof_pin:str
    @property
    def auth_pin(self):return (self.pin,self.proof_pin)
    def commit_spectrum(self,y):
        require(type(y)is np.ndarray and y.dtype==np.int64 and y.ndim==1 and 0<len(y)<=512 and type(self.pin)is str and len(self.pin)==64,'exact spectrum commitment');return sha256(bytes.fromhex(self.pin)+sha256(y.astype('<i8',copy=False).tobytes()).digest()).hexdigest()
    def seal_transport(self):
        return sha256(wire_encode([self.width,self.mode,[(s.key,hex(s.mask),s.proof)for s in self.slots],sha256(self.meta).hexdigest(),self.seal,self.original_bytes,self.kind,sha256(self.packet).hexdigest()])).hexdigest()
    def envelope(self):return Envelope(self.slots,self.width,self.mode,self.meta,self.seal,self.original_bytes)
    def metadata(self,policy):return unpack_meta(self.meta,sum(s.mask.bit_count()for s in self.slots),policy)
    def valid(self,policy,d):
        try:
            require(type(self.slots)is tuple and 0<len(self.slots)<=16 and all(valid_slot(s)for s in self.slots)and len({s.key for s in self.slots})==len(self.slots),'transport slots')
            n=sum(s.mask.bit_count()for s in self.slots);require(n<=policy.max_facets,'transport facets');ids,_,bits=self.metadata(policy);a=sum(bits);require(set(ids)<={0,*[i for i,_ in d]},'unknown transport template')
            require(type(self.width)is int and self.width in ((0,256,512)if policy.carrier=='geo'else (0,))and type(self.mode)is int and self.mode in MODES+(LATTICE,)and type(self.meta)is bytes and type(self.seal)is str and len(self.seal)==64 and type(self.original_bytes)is int and 0<=self.original_bytes<=16*max(self.width,2*a)+256,'transport original shape')
            require((a==0 and self.width==0 and self.original_bytes==0 and self.mode==RAW)or(a>0 and (policy.carrier=='flat'or self.width and 2*a<=self.width)),'transport residual shape')
            require(self.kind in KINDS and type(self.packet)is bytes and len(self.packet)<=max(self.original_bytes,131072)and ((self.kind=='original'and len(self.packet)==self.original_bytes)or(self.kind!='original'and self.mode==LATTICE and a>0 and len(self.packet)<self.original_bytes and (self.kind not in('outer3','adic8')or policy.carrier=='geo'))),'transport packet shape')
            return self.pin==self.seal_transport()and type(self.proof_pin)is str and len(self.proof_pin)==64 and (self.kind!='original'or self.proof_pin==self.pin)
        except (ValueError,TypeError,AttributeError,OverflowError):return False
    def restore(self,policy,d,source_mode='python',stats=None,work=32<<20):
        require(self.valid(policy,d),'current immutable transport page pin');p=source_restore.restore(self.envelope(),self.packet,policy,d,source_mode,stats,work) if self.kind=='adic8' else self.envelope().restore(self.kind,self.packet,policy,d)
        if self.kind!='original':
            n=sum(self.metadata(policy)[2]);y=words(p.payload,self.width if policy.carrier=='geo'else 2*n);require(self.proof_pin==self.commit_spectrum(y),'original independently restored spectrum commitment')
        return p
    def decode(self,policy,d,cache,stats,source_mode='python'):
        try:
            t=perf_counter_ns();p=self.restore(policy,d,source_mode,stats,cache.work);stats['restore_ns']+=perf_counter_ns()-t;stats['restore_calls']+=1;return checked(p,policy,d,cache,stats,'vector')
        except (ValueError,TypeError,AttributeError,OverflowError,IndexError):stats['restore_refused']+=1;return None
    def decode_read(self,policy,d,cache,stats,read_mode,basis_cache=None,source_mode='python'):
        require(read_mode in('strict','dense','bitset','cached'),'explicit direct read policy')
        if read_mode=='strict'or self.kind=='original':return self.decode(policy,d,cache,stats,source_mode)
        try:return direct.decode(self,policy,d,cache,stats,read_mode,basis_cache)
        except (ValueError,TypeError,AttributeError,OverflowError,IndexError,np.linalg.LinAlgError):stats['direct_fallback']+=1;return self.decode(policy,d,cache,stats,'python')
    @classmethod
    def make(cls,p,policy,d,method,stats,source_mode='python',work=32<<20):
        require(method in('raw','generic','geo','adic')and type(p)is Page and p.valid(policy,d),'fixed transport encoder')
        e=Envelope.from_page(p,policy,d);opts={'original':p.payload}
        if method!='raw'and p.mode==LATTICE:
            n=e.lattice(policy);geo=policy.carrier=='geo';size=p.width if geo else 2*n;y=words(p.payload,size);lim=2*n*Q if geo else Q;require(np.all(y>=-lim)and np.all(y<=lim),'exact original lattice spectrum')
            t=perf_counter_ns();opts['generic']=bitpack.pack(y);stats['generic_encode_ns']+=perf_counter_ns()-t
            if geo and method in('geo','adic'):
                t=perf_counter_ns()
                try:q,_=parity.encode(e.layout(policy),y,3);opts['outer3']=parity.outer_from_standalone(q)
                except (ValueError,TypeError,AttributeError,OverflowError):stats['geometric_encode_refused']+=1
                stats['geometric_encode_ns']+=perf_counter_ns()-t
            if geo and method=='adic':
                t=perf_counter_ns()
                try:opts['adic8']=encoder.encode_fixed(e.layout(policy),y,stats)
                except (ValueError,TypeError,AttributeError,OverflowError,OSError):
                    stats['native_encoder_fallback']+=1
                    try:opts['adic8']=basis.encode_fixed(e.layout(policy),y)
                    except (ValueError,TypeError,AttributeError,OverflowError):stats['adic_encode_refused']+=1
                stats['adic_encode_ns']+=perf_counter_ns()-t
        # Same framing overhead for every fixed TransportPage (even raw),
        # so choose exact shortest packet; no compression if not shorter.
        for kind,sig in sorted(opts.items(),key=lambda kv:(len(kv[1]),KINDS[kv[0]])):
            try:
                if kind=='adic8':
                    try:require(source_restore.restore(e,sig,policy,d,source_mode,stats,work)==p,'byte-exact original Page reconstruction')
                    except (ValueError,TypeError,AttributeError,OverflowError,IndexError):
                        stats['native_encoder_original_refused']+=1;sig=basis.encode_fixed(e.layout(policy),y);require(source_restore.restore(e,sig,policy,d,'python',stats,work)==p,'strict Python fallback exact original Page reconstruction')
                else:require(e.restore(kind,sig,policy,d)==p,'byte-exact original Page reconstruction')
                q=cls(e.slots,e.width,e.mode,e.meta,e.seal,e.payload_bytes,kind,sig,'','');pin=q.seal_transport();q=cls(q.slots,q.width,q.mode,q.meta,q.seal,q.original_bytes,q.kind,q.packet,pin,'');proof=pin if kind=='original'else q.commit_spectrum(y);z=cls(q.slots,q.width,q.mode,q.meta,q.seal,q.original_bytes,q.kind,q.packet,pin,proof);require(z.valid(policy,d),'fixed compressed page envelope');stats['encoded_'+kind]+=1;return z
            except (ValueError,TypeError,AttributeError,OverflowError,IndexError):stats['transport_candidate_refused']+=1
        raise ValueError('no exact original page packet')
@dataclass(frozen=True,slots=True)
class TransportMemory:
    owner:object
    policy:Policy
    epoch:int
    templates:tuple
    pages:tuple
    generation:str
    transport_root:str
    _index:object=field(repr=False,compare=False)
    @property
    def predicates(self):return self.policy.predicates
    def current(self):return self.owner._atlas.epoch==self.epoch
    def root(self):return digest([self.generation,self.epoch,[p.auth_pin for p in self.pages]])
    def content_current(self):
        try:
            require(type(self.policy)is Policy and valid_dictionary(self.templates,self.policy)and type(self.pages)is tuple and all(type(p)is TransportPage and p.valid(self.policy,self.templates)for p in self.pages),'transport memory content')
            index={s.key:i for i,p in enumerate(self.pages)for s in p.slots};use,anchors=refs(self.pages,self.policy);ids={i for i,_ in self.templates}
            return len(index)==sum(len(p.slots)for p in self.pages)and dict(self._index)==index and ids==set(use)==set(anchors)and all(anchors[i]>0 for i in ids)and self.generation==digest(m_header(self.policy,self.templates,self.pages))and self.transport_root==self.root()
        except (ValueError,TypeError,AttributeError):return False
    @classmethod
    def assemble(cls,owner,policy,epoch,d,pages):
        pages=tuple(sorted(pages,key=lambda p:min(s.key for s in p.slots)));gen=digest(m_header(policy,d,pages));pin=digest([gen,epoch,[p.auth_pin for p in pages]]);m=cls(owner,policy,epoch,d,pages,gen,pin,MappingProxyType({s.key:i for i,p in enumerate(pages)for s in p.slots}));require(m.content_current(),'malformed sole transport M');return m
    def wire(self):
        h=wire_encode(m_header(self.policy,(),self.pages));d=bytes((len(self.templates),))+b''.join(struct.pack('<B3d',i,*p)for i,p in self.templates);body=b''.join(struct.pack('<IIIB',len(p.meta),len(p.packet),p.original_bytes,KINDS[p.kind])+p.meta+p.packet for p in self.pages)
        return VERSION+struct.pack('<I',len(h))+h+d+body+self.generation.encode()+struct.pack('<Q',self.epoch)+bytes.fromhex(self.transport_root)
    @classmethod
    def from_wire(cls,owner,raw,source_mode='python',stats=None,work=32<<20):
        require(type(raw)is bytes and len(VERSION)+4+105<=len(raw)<=64<<20 and raw.startswith(VERSION),'bounded transport memory wire')
        pos=len(VERSION);hlen=struct.unpack_from('<I',raw,pos)[0];pos+=4;require(0<hlen<=min(16<<20,len(raw)-pos-105),'bounded canonical page directory');header=json.loads(raw[pos:pos+hlen]);pos+=hlen;require(type(header)is list and len(header)==3 and header[1]==[]and type(header[0])is list and len(header[0])==8 and type(header[2])is list,'exact transport directory');p=header[0];policy=Policy(tuple(p[0]),*p[1:]);desc=header[2];require(len(desc)<=65536 and pos<len(raw),'bounded pages')
        n=raw[pos];pos+=1;require(n<=policy.max_entries and pos+25*n<=len(raw)-104,'bounded dictionary');d=[]
        for _ in range(n):
            i,a,b,c=struct.unpack_from('<B3d',raw,pos);pos+=25;d.append((i,(a,b,c)))
        pages=[];kinds={v:k for k,v in KINDS.items()}
        for entry in desc:
            require(type(entry)is list and len(entry)==4 and type(entry[3])is list and 0<len(entry[3])<=16,'exact page directory row')
            width,modeoseal,seal0,slots0=entry;slots=tuple(Slot(tuple(k),int(mask,16),proof)for k,mask,proof in slots0)
            require(pos+13<=len(raw)-104,'truncated packet header');ml,pl,ol,kind=struct.unpack_from('<IIIB',raw,pos);pos+=13;require(kind in kinds and ml+pl<=len(raw)-104-pos,'bounded exact packet lanes')
            meta=raw[pos:pos+ml];pos+=ml;packet=raw[pos:pos+pl];pos+=pl;q=TransportPage(slots,width,modeoseal,meta,seal0,ol,kinds[kind],packet,'','');pin=q.seal_transport();q=TransportPage(q.slots,q.width,q.mode,q.meta,q.seal,q.original_bytes,q.kind,q.packet,pin,'')
            if q.kind=='original':proof=pin
            else:
                restored=source_restore.restore(q.envelope(),q.packet,policy,tuple(d),source_mode,stats,work) if q.kind=='adic8' else q.envelope().restore(q.kind,q.packet,policy,tuple(d));n=sum(q.metadata(policy)[2]);y=words(restored.payload,q.width if policy.carrier=='geo'else 2*n);proof=q.commit_spectrum(y);del restored
            page=TransportPage(q.slots,q.width,q.mode,q.meta,q.seal,q.original_bytes,q.kind,q.packet,pin,proof);pages.append(page)
        require(len(raw)-pos==104,'trailing or truncated transport wire');gen=raw[pos:pos+64].decode('ascii');pos+=64;epoch=struct.unpack_from('<Q',raw,pos)[0];pos+=8;root=raw[pos:pos+32].hex();m=cls.assemble(owner,policy,epoch,tuple(d),tuple(pages));require(m.generation==gen and m.transport_root==root and m.wire()==raw,'exact canonical transport wire identity');return m
    def allocation(self):
        db=1+25*len(self.templates);directory=len(wire_encode(m_header(self.policy,(),self.pages)))+4+13*len(self.pages);meta=sum(len(p.meta)for p in self.pages);payload=sum(len(p.packet)for p in self.pages);total=len(VERSION)+db+directory+meta+payload+72+32;require(total==len(self.wire()),'actual transport wire accounting');use,anchors=refs(self.pages,self.policy)
        return dict(dictionary=db,directory=directory,metadata=meta,payload=payload,total=total,pages=len(self.pages),entries=len(self.templates),geometry_width={str(w):sum(p.width==w for p in self.pages)for w in(0,256,512)},references=sum(use.values()),anchors=sum(anchors.values()),kinds=dict(Counter(p.kind for p in self.pages)),original_payload=sum(p.original_bytes for p in self.pages),format_bytes=len(VERSION)+32)
