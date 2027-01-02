"""Canonical nested triangle suffix stream, current source reissue only."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from ..goa_orange.cross_space import Receipt
from .current_facet_scope import _CurrentFacetScope
from .role_refinement import _field
from .triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from .triangular_facet_wire import TriangleReceipt,_pack,_unpack,encode_triangle_wire,triangle_receipt_wire
from .quantized_facet_wire import _scope_sha

def _levels(levels,dimension):
    if type(levels)is not tuple or not 1<=len(levels)<=16 or not 1<=dimension<=64:raise ValueError('bounded triangle prefix inventory')
    result=[]
    for level in levels:
        k=np.asarray(level)
        if k.shape!=(dimension,)or k.dtype.kind not in 'iu' or (k<0).any()or(k>16).any():raise ValueError('bounded triangle depths')
        if result and ((k<result[-1]).any()or np.array_equal(k,result[-1])):raise ValueError('strictly nested triangle depths')
        result.append(k.astype(np.int64,copy=True))
    return tuple(result)

def encode_triangle_prefix_stream(envelopes):
    if type(envelopes)is not tuple or not 1<=len(envelopes)<=16 or any(type(e)is not TriangleEnvelope for e in envelopes):raise ValueError('bounded triangle envelopes')
    d=len(envelopes[0].depths);_levels(tuple(e.depths for e in envelopes),d)
    wire=bytearray(b'GTQ1'+bytes((d,len(envelopes))))
    previous=(0,)*d;codes=(0,)*d
    for e in envelopes:
        delta=tuple(a-b for a,b in zip(e.depths,previous))
        if any((n>>(2*k))!=o for n,o,k in zip(e.codes,codes,delta)):raise ValueError('non-nested triangle child path')
        if len(set(delta))==1:wire.append(delta[0])
        else:wire.append(255);wire.extend(_pack(delta,(5,)*d))
        suffix=tuple(n&((1<<(2*k))-1)for n,k in zip(e.codes,delta))
        wire.extend(_pack(suffix,tuple(2*k for k in delta)))
        previous=e.depths;codes=e.codes
    return bytes(wire)

def decode_triangle_prefix_stream(wire,*,engine='vectorized'):
    if type(wire)is not bytes or not 7<=len(wire)<=1024 or wire[:4]!=b'GTQ1' or engine not in ('scalar','vectorized'):raise ValueError('bounded triangle stream')
    d,count=wire[4:6]
    if not 1<=d<=64 or not 1<=count<=16:raise ValueError('bounded triangle stream dimensions')
    start=6;prev=(0,)*d;codes=(0,)*d;out=[]
    for i in range(count):
        if start>=len(wire):raise ValueError('short triangle prefix')
        flag=wire[start];start+=1
        if flag<=16:delta=(flag,)*d
        elif flag==255:
            size=(5*d+7)//8
            if start+size>len(wire):raise ValueError('short triangle depth increments')
            delta=_unpack(wire[start:start+size],(5,)*d);start+=size
            if max(delta)>16 or len(set(delta))==1:raise ValueError('noncanonical triangle increments')
        else:raise ValueError('unsupported triangle increment')
        depths=tuple(a+b for a,b in zip(prev,delta))
        if max(depths)>16 or (i>0 and not any(delta)):raise ValueError('non-nested triangle depths')
        size=(2*sum(delta)+7)//8
        if start+size>len(wire):raise ValueError('short triangle child suffix')
        suffix=_unpack(wire[start:start+size],tuple(2*k for k in delta));start+=size
        codes=tuple((a<<(2*k))|v for a,k,v in zip(codes,delta,suffix))
        out.append(TriangleEnvelope(depths,codes,engine=engine));prev=depths
    if start!=len(wire):raise ValueError('trailing triangle prefix bytes')
    return tuple(out)

@dataclass(frozen=True)
class TriangleProgressiveReceipt:
    receipts:tuple
    path_stream:bytes
    wire:bytes
    source_calls:int
    source_bytes:int
    repeated_whole_wire_bytes:int
    repeated_coordinate_wire_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def issue_progressive_triangle(body,*,namespace,spec,request,levels,engine='vectorized'):
    if engine not in ('scalar','vectorized'):raise ValueError('known triangle engine')
    levels=_levels(levels,len(spec.labels))
    scope=_CurrentFacetScope(body,namespace,spec,(),(request,),1)
    if scope.status!='ready':return None
    packet=scope.packets[request];rc=Receipt(packet,body.read(packet));fw=rc.frame.wire()
    q=rc.key;f=sha256(fw).hexdigest();source_bytes=len(packet)+len(fw)
    p,why,proof=_field(rc.frame,rc,request,spec.labels,spec.key,(q,f,len(fw),rc.roles))
    if why is not None or ((levels[-1]>0)&~np.isfinite(p).all(-1)).any():return None
    sh=_scope_sha(namespace,spec)
    # Compute finest path once and slice exact child prefixes; no extra
    # numerical quantization, source read or source frame serialization.
    fine=triangular_envelope(p,levels[-1],engine=engine)
    envelopes=tuple(TriangleEnvelope(tuple(map(int,k)),tuple(code>>(2*(int(last)-int(cur)))for code,last,cur in zip(fine.codes,levels[-1],k)),engine=engine)for k in levels)
    receipts=[]
    for e in envelopes:
        wire=encode_triangle_wire(e)
        bind=sha256(encode(dict(version='goa.triangle-current.v1',scope=sh,query=q,anchor=request.anchor,identity=request.identity,frame=f,wire=wire.hex()))).hexdigest()
        receipts.append(TriangleReceipt(namespace,sh,q,request.anchor,request.identity,wire,proof,bind,e.logical_bits,len(wire),1,source_bytes))
    receipts=tuple(receipts)
    stream=encode_triangle_prefix_stream(envelopes)
    bind=sha256(encode(dict(version='goa.triangle-progressive-current.v1',scope=sh,query=q,anchor=request.anchor,identity=request.identity,frame=f,stream=stream.hex()))).hexdigest()
    s=proof
    meta=encode(dict(version='goa.triangle-progressive-current.v1',namespace=namespace,scope=sh,query=q,anchor=request.anchor,identity=request.identity,
        source=dict(block=s.block,status=s.status,frame=s.frame_sha,pins=s.pins,role=s.role),binding=bind))
    if len(meta)>128<<10:raise ValueError('triangle progressive metadata cap')
    wire=b'GTP1'+len(meta).to_bytes(4,'big')+meta+stream
    # Calculate complete exact G74 receipt sizes without repeating proof
    # construction: equal source metadata and binding hex length.
    first=triangle_receipt_wire(receipts[0],engine=engine)
    metadata_size=len(first)-receipts[0].coordinate_wire_bytes
    coordinate=sum(r.coordinate_wire_bytes for r in receipts)
    return TriangleProgressiveReceipt(receipts,stream,wire,1,source_bytes,metadata_size*len(receipts)+coordinate,coordinate)

def verify_progressive_triangle_wire(body,*,namespace,spec,request,wire,engine='vectorized'):
    if type(wire)is not bytes or not 16<=len(wire)<=(128<<10)+1032 or wire[:4]!=b'GTP1':raise ValueError('bounded progressive triangle receipt')
    n=int.from_bytes(wire[4:8],'big')
    if not 1<=n<=128<<10 or 8+n>=len(wire):raise ValueError('bounded progressive triangle metadata')
    envelopes=decode_triangle_prefix_stream(wire[8+n:],engine=engine)
    current=issue_progressive_triangle(body,namespace=namespace,spec=spec,request=request,levels=tuple(e.depths for e in envelopes),engine=engine)
    if current is None or current.wire!=wire:return None
    return envelopes,current
