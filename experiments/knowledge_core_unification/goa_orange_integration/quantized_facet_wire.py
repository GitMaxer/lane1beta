"""Canonical precision-quantized candidate geometry, not source authority."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from .prepared_facet_metric import _validate
from .interval_facet_geometry import Envelope
from .current_facet_scope import _CurrentFacetScope

def encode_precision(point,bits):
    p=np.asarray(point,dtype=np.float64);k=np.asarray(bits)
    if p.ndim!=2 or p.shape[1]!=3 or not 1<=len(p)<=64 or k.shape!=(len(p),)or k.dtype.kind not in 'iu' or (k<0).any()or(k>8).any():raise ValueError('bounded facet precision')
    known,p=_validate(p)
    if ((k>0)&~known).any():raise ValueError('missing source facet cannot be encoded')
    header=bytearray(b'GQ1'+bytes([len(p)]))
    for i in range(0,len(k),2):header.append(int(k[i])<<4|int(k[i+1])if i+1<len(k)else int(k[i])<<4)
    payload=0;nb=0
    for i,b in enumerate(k.tolist()):
        if not b:continue
        L=1<<b
        for value in p[i]:
            code=min(L-1,int(np.floor(value*L)))
            payload=(payload<<b)|code;nb+=b
    pad=(-nb)%8
    return bytes(header)+(payload<<pad).to_bytes((nb+7)//8,'big')

def decode_precision(wire):
    if type(wire)is not bytes or not 5<=len(wire)<=228 or wire[:3]!=b'GQ1':raise ValueError('canonical bounded precision packet')
    d=wire[3]
    if not 1<=d<=64:raise ValueError('bounded precision facet count')
    hs=4+(d+1)//2
    if len(wire)<hs:raise ValueError('short precision metadata')
    k=tuple(v for byte in wire[4:hs]for v in (byte>>4,byte&15))
    if (d%2 and k[-1])or any(v>8 for v in k):raise ValueError('noncanonical precision metadata')
    k=k[:d];nb=3*sum(k);pad=(-nb)%8
    if len(wire)!=hs+(nb+7)//8:raise ValueError('wrong precision packet length')
    payload=int.from_bytes(wire[hs:],'big')
    if payload&((1<<pad)-1):raise ValueError('noncanonical precision padding')
    payload>>=pad;remaining=nb
    lo=np.zeros((d,3));hi=np.ones((d,3))
    for i,b in enumerate(k):
        if not b:continue
        for j in range(3):
            remaining-=b;code=(payload>>remaining)&((1<<b)-1)
            lo[i,j]=code/(1<<b);hi[i,j]=(code+1)/(1<<b)
    return Envelope(lo,hi,nb),k

@dataclass(frozen=True)
class PrecisionReceipt:
    namespace:str
    scope_sha:str
    query_sha:str
    anchor:str
    identity:str
    precision:bytes
    source:object
    binding_sha:str
    logical_bits:int
    coordinate_wire_bytes:int
    source_calls:int
    source_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def _scope_sha(namespace,spec):
    return sha256(encode(dict(namespace=namespace,chart=spec.key,scope=spec.scope,context=spec.context,time=spec.time,labels=spec.labels))).hexdigest()

def issue_current_precision(body,*,namespace,spec,request,bits):
    # All caller-controlled precision values validated before source read.
    k=np.asarray(bits)
    if k.shape!=(len(spec.labels),)or k.dtype.kind not in 'iu' or (k<0).any()or(k>8).any():raise ValueError('bounded explicit precision inventory')
    k=k.copy()
    scope=_CurrentFacetScope(body,namespace,spec,(),(request,),1)
    return _issue_with_scope(scope,namespace,spec,request,k)

def _issue_with_scope(scope,namespace,spec,request,k):
    if scope.status!='ready':return None
    p,reason,proof=scope.current(request)
    if reason is not None:return None
    if ((k>0)&~np.isfinite(p).all(-1)).any():return None
    wire=encode_precision(p,k);e,_=decode_precision(wire)
    sh=_scope_sha(namespace,spec);q=scope.ref_wire(request)[2]
    bind=sha256(encode(dict(version='goa.precision-current.v1',scope=sh,query=q,anchor=request.anchor,identity=request.identity,frame=proof.frame_sha,wire=wire.hex()))).hexdigest()
    return PrecisionReceipt(namespace,sh,q,request.anchor,request.identity,wire,proof,bind,e.logical_bits,len(wire),scope.source_calls,scope.source_bytes)

def verify_current_precision(body,*,namespace,spec,request,receipt):
    """Cold receiver rereads actual source; detached packet alone never current."""
    if type(receipt)is not PrecisionReceipt:return None
    e,k=decode_precision(receipt.precision)
    now=issue_current_precision(body,namespace=namespace,spec=spec,request=request,bits=k)
    # Runtime accounting can be compared separately; all identity and exact
    # source proof must match, even on equal geometric values after revision.
    if now is None or now!=receipt:return None
    return e,now

def receipt_metadata(receipt):
    if type(receipt)is not PrecisionReceipt:raise ValueError('typed precision receipt')
    s=receipt.source
    return encode(dict(version='goa.precision-current.v1',namespace=receipt.namespace,scope=receipt.scope_sha,query=receipt.query_sha,anchor=receipt.anchor,identity=receipt.identity,source=dict(block=s.block,status=s.status,frame=s.frame_sha,pins=s.pins,role=s.role),binding=receipt.binding_sha))

def receipt_wire(receipt):
    meta=receipt_metadata(receipt)
    decode_precision(receipt.precision)
    if len(meta)>128<<10:raise ValueError('receipt metadata cap')
    return b'GQR1'+len(meta).to_bytes(4,'big')+meta+receipt.precision

def verify_current_precision_wire(body,*,namespace,spec,request,wire):
    # Parse only bounded framing and numeric packet. Do not interpret
    # caller-authored provenance as trusted: reissue and compare the entire
    # canonical wire against one fresh actual source read.
    if type(wire)is not bytes or not 13<=len(wire)<=(128<<10)+236 or wire[:4]!=b'GQR1':raise ValueError('bounded receipt wire')
    n=int.from_bytes(wire[4:8],'big')
    if not 1<=n<=128<<10 or 8+n>=len(wire):raise ValueError('bounded metadata length')
    e,k=decode_precision(wire[8+n:])
    now=issue_current_precision(body,namespace=namespace,spec=spec,request=request,bits=k)
    if now is None or receipt_wire(now)!=wire:return None
    return e,now
