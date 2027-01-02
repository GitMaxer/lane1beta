"""Canonical oriented triangle domains with actual current HKB provenance."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from .current_facet_scope import _CurrentFacetScope
from .triangular_facet_geometry import TriangleEnvelope,triangular_envelope

def _pack(values,widths):
    data=bits=0
    for v,w in zip(values,widths,strict=True):data=(data<<w)|v;bits+=w
    return (data<<((-bits)%8)).to_bytes((bits+7)//8,'big')

def _unpack(data,widths):
    bits=sum(widths);pad=(-bits)%8
    if len(data)!=(bits+7)//8:raise ValueError('wrong packed length')
    v=int.from_bytes(data,'big')
    if v&((1<<pad)-1):raise ValueError('noncanonical padding')
    v>>=pad;remaining=bits;out=[]
    for w in widths:
        remaining-=w;out.append((v>>remaining)&((1<<w)-1))
    return tuple(out)

def encode_triangle_wire(envelope):
    if type(envelope)is not TriangleEnvelope:raise ValueError('typed triangle envelope')
    d=len(envelope.depths);uniform=len(set(envelope.depths))==1
    header=b'GT1'+bytes((d,envelope.depths[0]if uniform else 255))
    if not uniform:header+=_pack(envelope.depths,(5,)*d)
    return header+_pack(envelope.codes,tuple(2*k for k in envelope.depths))

def decode_triangle_wire(wire,*,engine='scalar'):
    if type(wire)is not bytes or not 5<=len(wire)<=301 or wire[:3]!=b'GT1':raise ValueError('bounded triangle packet')
    d,flag=wire[3:5]
    if not 1<=d<=64:raise ValueError('bounded triangle facet count')
    if flag<=16:depths=(flag,)*d;start=5
    elif flag==255:
        start=5+(5*d+7)//8
        if len(wire)<start:raise ValueError('short triangle depth inventory')
        depths=_unpack(wire[5:start],(5,)*d)
        if max(depths)>16 or len(set(depths))==1:raise ValueError('noncanonical triangle depth inventory')
    else:raise ValueError('unsupported triangle precision')
    codes=_unpack(wire[start:],tuple(2*k for k in depths))
    return TriangleEnvelope(depths,codes,engine=engine)

@dataclass(frozen=True)
class TriangleReceipt:
    namespace:str
    scope_sha:str
    query_sha:str
    anchor:str
    identity:str
    packet:bytes
    source:object
    binding_sha:str
    logical_bits:int
    coordinate_wire_bytes:int
    source_calls:int
    source_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def issue_current_triangle(body,*,namespace,spec,request,depths,engine='scalar'):
    if engine not in ('scalar','vectorized'):raise ValueError('known triangle engine')
    k=np.asarray(depths)
    if k.shape!=(len(spec.labels),)or k.dtype.kind not in 'iu' or (k<0).any()or(k>16).any():raise ValueError('bounded explicit triangle inventory')
    k=k.copy();scope=_CurrentFacetScope(body,namespace,spec,(),(request,),1)
    if scope.status!='ready':return None
    p,why,proof=scope.current(request)
    if why is not None or ((k>0)&~np.isfinite(p).all(-1)).any():return None
    e=triangular_envelope(p,k,engine=engine);wire=encode_triangle_wire(e)
    sh=sha256(encode(dict(namespace=namespace,chart=spec.key,scope=spec.scope,context=spec.context,time=spec.time,labels=spec.labels))).hexdigest()
    q=scope.ref_wire(request)[2]
    bind=sha256(encode(dict(version='goa.triangle-current.v1',scope=sh,query=q,anchor=request.anchor,identity=request.identity,frame=proof.frame_sha,wire=wire.hex()))).hexdigest()
    return TriangleReceipt(namespace,sh,q,request.anchor,request.identity,wire,proof,bind,e.logical_bits,len(wire),scope.source_calls,scope.source_bytes)

def triangle_receipt_wire(receipt,*,engine='scalar'):
    if type(receipt)is not TriangleReceipt:raise ValueError('typed triangle receipt')
    decode_triangle_wire(receipt.packet,engine=engine);s=receipt.source
    meta=encode(dict(version='goa.triangle-current.v1',namespace=receipt.namespace,scope=receipt.scope_sha,query=receipt.query_sha,anchor=receipt.anchor,identity=receipt.identity,source=dict(block=s.block,status=s.status,frame=s.frame_sha,pins=s.pins,role=s.role),binding=receipt.binding_sha))
    if len(meta)>128<<10:raise ValueError('triangle receipt metadata cap')
    return b'GTR1'+len(meta).to_bytes(4,'big')+meta+receipt.packet

def verify_current_triangle_wire(body,*,namespace,spec,request,wire,engine='scalar'):
    if type(wire)is not bytes or not 13<=len(wire)<=(128<<10)+309 or wire[:4]!=b'GTR1':raise ValueError('bounded triangle receipt')
    n=int.from_bytes(wire[4:8],'big')
    if not 1<=n<=128<<10 or 8+n>=len(wire):raise ValueError('bounded triangle metadata')
    e=decode_triangle_wire(wire[8+n:],engine=engine)
    now=issue_current_triangle(body,namespace=namespace,spec=spec,request=request,depths=e.depths,engine=engine)
    if now is None or triangle_receipt_wire(now,engine=engine)!=wire:return None
    return e,now
