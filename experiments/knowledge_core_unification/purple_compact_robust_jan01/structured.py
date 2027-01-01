"""Authenticated surviving geometry blocks + ordinal GF parity.
Only seekable compact codecs supported. Missing blocks reconstructed from
surviving authenticated numeric coordinates, never from source facts.
Semantic proposal may differ in erased bytes; explicit source gate required.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.compact_hybrid import RAW,FLOAT32,FIXED,RATIONAL,Q,R,_count,_scale,_unpack,decode
from ..hkb.hybrid_pages import HybridPage
from ..hkb.erasure import CENTER,TANGENT,_solve
from ..hkb.hybrid_erasure_codec import parity_matrix,_mod_solve
from ..hkb.superposition import TOL
from .parity import PageDescriptor,digest,group_tag,pack9,unpack9

def seekable(d,payload):
    n=_count(d.slots);prefix=(6*n+7)//8 if d.geo in ('hybrid','flat')else 0;count=(2*n if d.geo=='flat'else d.width-(n if d.geo=='hybrid'else 0))
    if d.mode==RAW:word=8
    elif d.mode in (FLOAT32,FIXED):word=4
    elif d.mode==RATIONAL:
        if len(payload)<=prefix or payload[prefix]not in (2,4):return None
        word=payload[prefix];prefix+=1
    else:return None
    if len(payload)!=prefix+count*word:return None
    return prefix,count,word

@dataclass(frozen=True)
class StructuredHeader:
    tag:str
    length:int
    prefix:int
    count:int
    word:int
    block_words:int
    anchor_r:int
    prefix_hash:str
    anchor_hash:str
    block_hash:str
    budget:int
    seal:str
    _validated:str=field(default='',init=False,repr=False,compare=False)
    def wire(self):return ['hkb.compact-structured-repair.v1',self.tag,self.length,self.prefix,self.count,self.word,self.block_words,self.anchor_r,self.prefix_hash,self.anchor_hash,self.block_hash,self.budget]
    @property
    def blocks(self):return (self.count+self.block_words-1)//self.block_words
    def extra_bytes(self):return len(encode(self.wire()))+64+32*self.blocks+(9*self.anchor_r+7)//8
    def intact(self):
        try:return self._validated==self.seal==digest(encode(self.wire())) and self.word in (2,4,8)and 0<=self.prefix<257 and 0<self.count<=512 and 1<=self.block_words<=self.count and 0<=self.anchor_r<257-self.prefix and (self.prefix>0 or self.anchor_r==0)and self.length==self.prefix+self.count*self.word and self.extra_bytes()<=self.budget
        except (ValueError,TypeError,AttributeError):return False

def enroll(d,payload,budget):
    require(type(d)is PageDescriptor and d.exact(payload)and d.geo in ('hybrid','bound')and type(budget)is int,'structured enrollment');layout=seekable(d,payload);require(layout is not None,'unsupported seekable codec');prefix,count,word=layout;tag=group_tag((d,));r=min(16,256-prefix)if prefix else 0
    chosen=None
    # Fixed independent ordinal protection first; smallest authenticated block
    # size under total cap. Drop parity only if no block fits, never pretend
    # discarded sidecar bytes are redundancy.
    for ar in range(r,-1,-1):
        for block in (1,2,4,8,12,16,24,32,48,64,96,128,192,256,512):
            b=min(block,count);h=StructuredHeader(tag,len(payload),prefix,count,word,b,ar,'0'*64,'0'*64,'0'*64,budget,'0'*64)
            if h.extra_bytes()<=budget:chosen=(b,ar);break
        if chosen:break
    require(chosen is not None,'structured metadata budget');block,r=chosen;anchor=np.frombuffer(payload[:prefix],np.uint8).astype(np.int64);symbols=parity_matrix(prefix,r)@anchor%257 if prefix else np.empty(0,np.int64);ap=pack9(symbols);body=payload[prefix:];hs=b''.join(sha256(body[i*word:min(i+block,count)*word]).digest()for i in range(0,count,block));h=StructuredHeader(tag,len(payload),prefix,count,word,block,r,digest(payload[:prefix]),digest(ap),digest(hs),budget,'');h=StructuredHeader(*h.wire()[1:],digest(encode(h.wire())));object.__setattr__(h,'_validated',h.seal);require(h.intact(),'structured seal');return h,ap,hs

def recover_prefix(h,damaged,erased,anchor_symbols):
    prefix=damaged[:h.prefix];lost=erased[:h.prefix];a=np.frombuffer(prefix,np.uint8).astype(np.int64)
    if type(anchor_symbols)is not np.ndarray or anchor_symbols.shape!=(h.anchor_r,)or anchor_symbols.dtype.kind not in'iu'or np.any((anchor_symbols< -1)|(anchor_symbols>256)):return None
    if not h.prefix:
        return b'' if not h.anchor_r and h.prefix_hash==digest(b'')and h.anchor_hash==digest(b'')else None
    m=parity_matrix(h.prefix,h.anchor_r);live=anchor_symbols>=0
    if lost.any():
        sol=_mod_solve(m[live][:,lost],(anchor_symbols[live]-m[live][:,~lost]@a[~lost])%257)
        if sol is None or np.any(sol>255):return None
        a[lost]=sol
    pred=m@a%257
    if np.any(pred[live]!=anchor_symbols[live])or digest(pack9(pred))!=h.anchor_hash:return None
    out=a.astype(np.uint8).tobytes();return out if digest(out)==h.prefix_hash else None

def numeric_words(d,h,prefix,body):
    n=_count(d.slots);scale=_scale(d.width,n,d.geo)
    if d.mode==RAW:return np.frombuffer(body,'<f8').astype(float)
    if d.mode==FLOAT32:return np.frombuffer(body,'<f4').astype(float)
    if d.mode==FIXED:return np.frombuffer(body,'<i4').astype(float)/Q
    if d.mode==RATIONAL:
        if prefix[-1]!=h.word:return None
        return np.frombuffer(body,'<i'+str(h.word)).astype(float)/(scale*R)
    return None

def pack_words(d,h,predicted):
    if d.mode==RAW:return np.asarray(predicted,dtype='<f8').tobytes()
    if d.mode==FLOAT32:return np.asarray(predicted,dtype='<f4').tobytes()
    if d.mode==FIXED:q=np.rint(predicted*Q);word=4
    elif d.mode==RATIONAL:q=np.rint(predicted*_scale(d.width,_count(d.slots),d.geo)*R);word=h.word
    else:return None
    if not np.isfinite(q).all()or np.any(q< -(1<<(8*word-1)))or np.any(q>=(1<<(8*word-1))):return None
    return q.astype('<i'+str(word)).tobytes()

def geometry_predict(d,signal,live,*,declared_residual=1e-8):
    """Pure affine tangent solve from surviving numeric geometry.
    No source access. Full rank + original LIMIT condition + declared residual.
    """
    from ..hkb.superposition import LIMIT
    n=_count(d.slots);page=HybridPage(d.slots,bytes(8*d.width),d.geo);a=page.design(d.seed)
    if d.geo=='hybrid':
        a=a[n:,np.arange(4*n)%4!=3];blocks=a[live].reshape(int(live.sum()),n,3);rhs=signal[live]-(blocks@CENTER[:3]).sum(axis=1);design=(blocks@TANGENT[:3,:2]).reshape(int(live.sum()),2*n)
    elif d.geo=='bound':
        blocks=a[live].reshape(int(live.sum()),n,4);rhs=signal[live]-(blocks@CENTER).sum(axis=1);design=(blocks@TANGENT).reshape(int(live.sum()),3*n)
    else:return None
    if len(rhs)<design.shape[1]or not np.isfinite(rhs).all():return None
    x,_,rank,s=np.linalg.lstsq(design,rhs,rcond=1e-12)
    if rank!=design.shape[1]or s[0]>LIMIT*s[-1]or max(abs(design@x-rhs),default=0)>declared_residual:return None
    if d.geo=='hybrid':p=x.reshape(-1,2)@TANGENT[:3,:2].T+CENTER[:3];pred=a@p.ravel()
    else:
        p=x.reshape(-1,3)@TANGENT.T+CENTER;o=p[:,3]*63;rounded=np.rint(o)
        if np.max(np.abs(o-rounded))>1e-6 or np.any(rounded<0)or np.any(rounded>63):return None
        p[:,3]=rounded/63.;pred=a@p.ravel()
    if np.max(np.abs(pred[live]-signal[live]),initial=0)>declared_residual:return None
    return pred

def repair(d,h,damaged,missing,anchor_symbols,block_hashes):
    """Authenticated block erasure repair. Unknown corruption in a live block
    refuses; partially erased block discarded wholesale. Final semantic
    proposal never claims original bytes unless original seal matches.
    """
    try:
        if not(type(d)is PageDescriptor and type(h)is StructuredHeader and h.intact()and group_tag((d,))==h.tag and type(damaged)is bytes and len(damaged)==h.length and type(missing)is tuple and len(set(missing))==len(missing)and all(type(i)is int and 0<=i<h.length for i in missing)and type(block_hashes)is bytes and len(block_hashes)==h.blocks*32 and digest(block_hashes)==h.block_hash):return 'invalid_packet',None
        erased=np.zeros(h.length,dtype=bool);erased[list(missing)]=True;prefix=recover_prefix(h,damaged,erased,anchor_symbols)
        if prefix is None:return 'ordinal_or_prefix_refused',None
        body=bytearray(damaged[h.prefix:]);live=np.ones(h.count,dtype=bool)
        for bi,i in enumerate(range(0,h.count,h.block_words)):
            j=min(i+h.block_words,h.count);start=i*h.word;end=j*h.word
            if erased[h.prefix+start:h.prefix+end].any():live[i:j]=False
            elif sha256(body[start:end]).digest()!=block_hashes[32*bi:32*(bi+1)]:return 'unmarked_corruption',None
        if live.all():
            candidate=prefix+bytes(body);return ('exact_repaired',candidate)if d.exact(candidate)else('original_seal_mismatch',None)
        signal=numeric_words(d,h,prefix,bytes(body));pred=geometry_predict(d,signal,live)
        if pred is None:return 'interference',None
        packed=pack_words(d,h,pred)
        if packed is None:return 'quantization_refused',None
        for i in np.flatnonzero(~live):body[i*h.word:(i+1)*h.word]=packed[i*h.word:(i+1)*h.word]
        payload=prefix+bytes(body)
        if d.exact(payload):return 'exact_repaired',payload
        fields=decode(d.slots,d.width,d.seed,d.geo,d.mode,payload)
        return ('semantic_proposal',payload)if fields is not None else('interference',None)
    except (ValueError,TypeError,AttributeError,OverflowError,IndexError,np.linalg.LinAlgError):return 'invalid_packet',None
