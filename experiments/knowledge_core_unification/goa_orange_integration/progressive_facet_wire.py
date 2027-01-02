"""One current-source frame, canonical ordered precision transcript."""
from dataclasses import dataclass,field
import numpy as np
from ..hkb.contract import encode
from .current_facet_scope import _CurrentFacetScope
from .quantized_facet_wire import _issue_with_scope,decode_precision,receipt_wire

@dataclass(frozen=True)
class ProgressiveReceipt:
    receipts:tuple
    wire:bytes
    source_calls:int
    source_bytes:int
    coordinate_wire_bytes:int
    repeated_whole_wire_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def _levels(levels,dimension):
    if type(levels)is not tuple or not 1<=len(levels)<=16:raise ValueError('bounded prefix inventory')
    result=[]
    for level in levels:
        k=np.asarray(level)
        if k.shape!=(dimension,)or k.dtype.kind not in 'iu' or (k<0).any()or(k>8).any():raise ValueError('bounded explicit prefix precision')
        if result and ((k<result[-1]).any()or np.array_equal(k,result[-1])):raise ValueError('strictly nested prefix precision')
        result.append(k.copy())
    return tuple(result)

def issue_progressive_receipt(body,*,namespace,spec,request,levels):
    levels=_levels(levels,len(spec.labels))
    scope=_CurrentFacetScope(body,namespace,spec,(),(request,),1)
    if scope.status!='ready':return None
    # Validate all observed requested facets before producing ANY receipt.
    p,why,proof=scope.current(request)
    if why is not None or ((levels[-1]>0)&~np.isfinite(p).all(-1)).any():return None
    receipts=tuple(_issue_with_scope(scope,namespace,spec,request,k)for k in levels)
    if any(r is None for r in receipts):return None
    first=receipts[0];s=first.source
    meta=encode(dict(version='goa.progressive-current.v1',namespace=namespace,scope=first.scope_sha,query=first.query_sha,anchor=first.anchor,identity=first.identity,
        source=dict(block=s.block,status=s.status,frame=s.frame_sha,pins=s.pins,role=s.role),bindings=tuple(r.binding_sha for r in receipts)))
    if len(meta)>128<<10:raise ValueError('progressive metadata cap')
    payload=b''.join(len(r.precision).to_bytes(2,'big')+r.precision for r in receipts)
    wire=b'GQS1'+len(meta).to_bytes(4,'big')+bytes([len(receipts)])+meta+payload
    return ProgressiveReceipt(receipts,wire,scope.source_calls,scope.source_bytes,sum(r.coordinate_wire_bytes for r in receipts),sum(len(receipt_wire(r))for r in receipts))

def verify_progressive_receipt(body,*,namespace,spec,request,wire):
    # Caller metadata is never trusted or parsed for authorization.
    if type(wire)is not bytes or not 16<=len(wire)<=(128<<10)+16*230+9 or wire[:4]!=b'GQS1':raise ValueError('bounded progressive receipt wire')
    n=int.from_bytes(wire[4:8],'big');count=wire[8];end=9+n
    if not 1<=n<=128<<10 or not 1<=count<=16 or end>=len(wire):raise ValueError('bounded transcript metadata')
    levels=[];envelopes=[]
    for _ in range(count):
        if end+2>len(wire):raise ValueError('short transcript prefix length')
        l=int.from_bytes(wire[end:end+2],'big');end+=2
        if not 5<=l<=228 or end+l>len(wire):raise ValueError('bounded transcript prefix')
        env,k=decode_precision(wire[end:end+l]);end+=l
        levels.append(k);envelopes.append(env)
    if end!=len(wire):raise ValueError('trailing transcript bytes')
    _levels(tuple(levels),len(spec.labels))
    current=issue_progressive_receipt(body,namespace=namespace,spec=spec,request=request,levels=tuple(levels))
    if current is None or current.wire!=wire:return None
    return tuple(envelopes),current
