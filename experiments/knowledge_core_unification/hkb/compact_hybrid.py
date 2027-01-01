"""Detached exact-tolerance page packing. Source checked after independent decode."""
from dataclasses import dataclass,field
from hashlib import sha256
import struct
import zlib
import numpy as np
from .contract import encode,require
from .body import KnowledgeBody
from .joint import factual
from .superposition import Slot,_probe,_field,values,TOL,LIMIT
from .hybrid_pages import HybridPage
from .affine_capacity import _valid_key

# Fixed codec IDs and scales: no test-fitted quantization thresholds.
RAW=0;FLOAT32=1;FIXED=2;ZIP=3;RESIDUAL=4;RATIONAL=5;GCD=6
MODES=(RAW,FLOAT32,FIXED,ZIP,RESIDUAL,RATIONAL,GCD)
NAMES={RAW:'float64',FLOAT32:'float32',FIXED:'fixed32',ZIP:'lossless-shuffle',RESIDUAL:'float32-residual',RATIONAL:'rational42',GCD:'rational-gcd'}
GEOMETRY=('hybrid','bound','flat')
Q=2**29
R=42*63
def _hash(b):return sha256(b).hexdigest()
def _count(slots):return sum(s.mask.bit_count() for s in slots)
def _values(slots,fields):return np.concatenate([values(fields[s.key]) for s in slots])
def _levels(rows):return np.rint(rows[:,3]*63).astype(np.uint8)
def _coordinate(slots,width,seed,geo,fields):
    n=_count(slots);x=_values(slots,fields).reshape(n,4)
    if geo=='flat':return _levels(x),x[:,:2].ravel()
    page=HybridPage(slots,bytes(width*8),geo)
    signal=page.design(seed)@x.ravel()
    return (_levels(x),signal[n:]) if geo=='hybrid' else (np.empty(0,np.uint8),signal)
def _scale(width,n,geo):
    return np.sqrt(width-n) if geo=='hybrid' else np.sqrt(width) if geo=='bound' else 1.
def _pack(signal,mode,scale):
    x=np.asarray(signal,dtype='<f8');m=len(x)
    if mode==RAW:return x.tobytes()
    if mode==FLOAT32:return x.astype('<f4').tobytes()
    if mode==FIXED:
        q=np.rint(x*Q)
        if np.max(np.abs(q))>=2**31:return None
        return q.astype('<i4').tobytes()
    if mode==GCD:
        q=np.rint(x*scale*R)
        if np.max(np.abs(q))>=2**31:return None
        q=q.astype(np.int64);g=max(1,int(np.gcd.reduce(np.abs(q))))
        q//=g;high=np.max(np.abs(q));size=1 if high<=127 else 2 if high<=32767 else 4
        raw=q.astype('<i'+str(size)).tobytes();compressed=zlib.compress(raw,9)
        return struct.pack('<IBB',g,size,int(len(compressed)<len(raw)))+(compressed if len(compressed)<len(raw) else raw)
    if mode==RATIONAL:
        q=np.rint(x*scale*R)
        if np.max(np.abs(q))>=2**31:return None
        size=2 if np.max(np.abs(q))<32768 else 4
        return bytes([size])+q.astype('<i'+str(size)).tobytes()
    if mode==ZIP:
        return zlib.compress(x.view(np.uint8).reshape(m,8).T.copy().tobytes(),level=9)
    if mode==RESIDUAL:
        f=x.astype('<f4');d=f.astype(float)
        # Exact byte correction where loss exceeds a fixed coordinate bound.
        mask=np.abs(x-d)>1e-11
        return f.tobytes()+np.packbits(mask,bitorder='little').tobytes()+x[mask].tobytes()
    return None

def _unpack(raw,m,mode,scale):
    try:
        if mode==RAW and len(raw)==8*m:return np.frombuffer(raw,'<f8')
        if mode==FLOAT32 and len(raw)==4*m:return np.frombuffer(raw,'<f4').astype(float)
        if mode==FIXED and len(raw)==4*m:return np.frombuffer(raw,'<i4').astype(float)/Q
        if mode==GCD and len(raw)>=6:
            g,size,zipflag=struct.unpack('<IBB',raw[:6])
            if not 0<g<2**31 or size not in (1,2,4) or zipflag not in (0,1):return None
            b=raw[6:]
            if zipflag:
                d=zlib.decompressobj();b=d.decompress(b,size*m+1)
                if not d.eof or d.unused_data or d.unconsumed_tail:return None
            if len(b)!=m*size:return None
            return np.frombuffer(b,'<i'+str(size)).astype(float)*(g/(scale*R))
        if mode==RATIONAL and raw and raw[0] in (2,4) and len(raw)==1+m*raw[0]:return np.frombuffer(raw[1:],'<i'+str(raw[0])).astype(float)/(scale*R)
        if mode==ZIP:
            d=zlib.decompressobj();buf=d.decompress(raw,8*m+1)
            if len(buf)!=8*m or not d.eof or d.unused_data or d.unconsumed_tail:return None
            return np.frombuffer(np.frombuffer(buf,np.uint8).reshape(8,m).T.copy().tobytes(),'<f8')
        if mode==RESIDUAL and len(raw)>=4*m+(m+7)//8:
            count=(m+7)//8;mask=np.unpackbits(np.frombuffer(raw[4*m:4*m+count],np.uint8),bitorder='little')
            if mask[m:].any():return None
            mask=mask[:m].astype(bool)
            if len(raw)!=4*m+count+8*mask.sum():return None
            out=np.frombuffer(raw[:4*m],'<f4').astype(float);out[mask]=np.frombuffer(raw[4*m+count:],'<f8');return out
    except (ValueError,TypeError,zlib.error,OverflowError):return None
    return None

def decode(slots,width,seed,geo,mode,payload):
    """No source reads or learned truth-dependent inverse."""
    n=_count(slots);k=0 if geo=='bound' else (6*n+7)//8
    if type(payload) is not bytes or len(payload)<k or geo not in GEOMETRY:return None
    bits=np.unpackbits(np.frombuffer(payload[:k],np.uint8),bitorder='little')
    if bits[6*n:].any():return None
    levels=bits[:6*n].reshape(-1,6)@np.array([1,2,4,8,16,32],dtype=np.uint8) if k else np.empty(0,np.uint8)
    m=2*n if geo=='flat' else width-(n if k else 0)
    x=_unpack(payload[k:],m,mode,_scale(width,n,geo))
    if x is None or not np.isfinite(x).all():return None
    if geo!='flat':
        signal=x if geo=='bound' else np.r_[levels/63.,x]
        page=HybridPage(slots,signal.astype('<f8').tobytes(),geo)
        if geo=='hybrid':return page.unbind(seed)
        # Fair quantized stock control: solve the unchanged bound geometry;
        # snap an ordinal only within the universally fixed guard and then
        # verify the entire source field (including exact level) at admission.
        # This is not a robust error-correction guarantee.
        a=page.design(seed);sol,_,rank,s=np.linalg.lstsq(a,signal,rcond=1e-12)
        if rank!=a.shape[1] or s[0]>LIMIT*s[-1] or np.max(np.abs(a@sol-signal))>TOL:return None
        rows=sol.reshape(n,4);o=rows[:,3]*63;rounded=np.rint(o)
        if np.max(np.abs(o-rounded))>1e-6 or np.any(rounded<0) or np.any(rounded>63):return None
        rows[:,3]=rounded/63.
        rows=rows.ravel();out={};i=0
        for slot in slots:
            j=i+4*slot.mask.bit_count();f=_field(slot,rows[i:j])
            if f is None:return None
            out[slot.key]=f;i=j
        return out
    pair=x.reshape(n,2);rows=np.column_stack((pair,1.-pair.sum(axis=1),levels/63.)).ravel()
    out={};i=0
    for s in slots:
        j=i+4*s.mask.bit_count();f=_field(s,rows[i:j])
        if f is None:return None
        out[s.key]=f;i=j
    return out

def _same(slots,actual,expected):
    return actual is not None and all(actual[s.key].mask==expected[s.key].mask and np.max(np.abs(values(actual[s.key])-values(expected[s.key])))<=TOL for s in slots)

def _wire(owner,slots,width,seed,geo,mode,payload):
    return encode(['hkb.compact-page.v1',owner._owner.namespace,width,seed,GEOMETRY.index(geo),mode,[(s.key,hex(s.mask),s.proof) for s in slots],_hash(payload)])

@dataclass(frozen=True)
class CompactPage:
    owner:KnowledgeBody
    slots:tuple
    width:int
    seed:int
    geo:str
    mode:int
    payload:bytes
    seal:str
    _validated:str=field(default='',init=False,compare=False,repr=False)

    @classmethod
    def capture(cls,body,slots,width,seed,geo,policy='adaptive'):
        require(type(body) is KnowledgeBody and type(slots) is tuple and len(slots)>0 and all(type(s) is Slot and _valid_key(s.key) for s in slots) and len(set(s.key for s in slots))==len(slots),'typed page')
        require(width in (256,512) and type(seed) is int and 0<=seed<2**32 and geo in GEOMETRY and 0<_count(slots)*4<=width,'geometry')
        epoch=body._atlas.epoch;expected={}
        for s in slots:
            f=factual(body,_probe(s.key));require(f.paired.rows and Slot.from_facts(s.key,f)==s,'source slot');expected[s.key]=f.paired
        ordinals,x=_coordinate(slots,width,seed,geo,expected);prefix=np.packbits(((ordinals[:,None]>>np.arange(6))&1).astype(np.uint8).ravel(),bitorder='little').tobytes();scale=_scale(width,_count(slots),geo)
        candidates=[]
        for mode in MODES if policy=='adaptive' else (policy,):
            raw=_pack(x,mode,scale)
            if raw is not None:candidates.append((prefix+raw,mode))
        # Greedy minimum serialized body among predeclared codecs that pass
        # exact source acquisition. No held queries/ future revisions accessed.
        for payload,mode in sorted(candidates,key=lambda pair:(len(pair[0]),pair[1])):
            found=decode(slots,width,seed,geo,mode,payload)
            if not _same(slots,found,expected):continue
            seal=_hash(_wire(body,slots,width,seed,geo,mode,payload))
            require(body._atlas.epoch==epoch,'concurrent mutation')
            out=cls(body,slots,width,seed,geo,mode,payload,seal);object.__setattr__(out,'_validated',seal);return out
        return None

    def allocation(self):
        d=len(_wire(self.owner,self.slots,self.width,self.seed,self.geo,self.mode,self.payload))+64
        return dict(payload=len(self.payload),metadata=d,total=d+len(self.payload))

    def recover(self):
        # Page-local source proof validation allows unchanged page after
        # unrelated source revisions. No global epoch claim is made.
        try:
            self.owner._atlas._check(self.owner._owner);epoch=self.owner._atlas.epoch
            if self._validated!=self.seal or self.seal!=_hash(_wire(self.owner,self.slots,self.width,self.seed,self.geo,self.mode,self.payload)):return 'invalid_seal',None
            out=decode(self.slots,self.width,self.seed,self.geo,self.mode,self.payload)
            if out is None:return 'interference',None
            expected={}
            for s in self.slots:
                f=factual(self.owner,_probe(s.key))
                if not f.paired.rows or Slot.from_facts(s.key,f)!=s:return 'source_mismatch',None
                expected[s.key]=f.paired
            if self.owner._atlas.epoch!=epoch or not _same(self.slots,out,expected):return 'source_mismatch',None
            return 'recovered',out
        except (ValueError,TypeError,AttributeError,OverflowError):return 'invalid_packet',None
