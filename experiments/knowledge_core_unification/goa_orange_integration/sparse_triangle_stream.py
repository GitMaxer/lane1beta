"""Minimum canonical incremental depth headers for true triangle paths."""
from .progressive_triangle_wire import _levels
from .triangular_facet_geometry import TriangleEnvelope
from .triangular_facet_wire import _pack,_unpack

def _header(delta):
    d=len(delta)
    if len(set(delta))==1:return bytes([delta[0]])
    choices=[]
    if max(delta)<=1:choices.append(bytes([254])+_pack(delta,(1,)*d))
    changed=tuple((i,k)for i,k in enumerate(delta)if k)
    entries=tuple(v for pair in changed for v in pair)
    choices.append(bytes((253,len(changed)))+_pack(entries,(6,5)*len(changed)))
    choices.append(bytes([255])+_pack(delta,(5,)*d))
    # deterministic tie priority order: mask, sparse, dense
    return min(choices,key=len)

def encode_sparse_triangle_stream(envelopes):
    if type(envelopes)is not tuple or not 1<=len(envelopes)<=16 or any(type(e)is not TriangleEnvelope for e in envelopes):raise ValueError('bounded triangle stream')
    d=len(envelopes[0].depths);_levels(tuple(e.depths for e in envelopes),d)
    wire=bytearray(b'GTQ2'+bytes((d,len(envelopes))));prev=(0,)*d;codes=(0,)*d
    for e in envelopes:
        delta=tuple(a-b for a,b in zip(e.depths,prev))
        if any((n>>(2*k))!=o for n,o,k in zip(e.codes,codes,delta)):raise ValueError('non-nested triangle path')
        wire.extend(_header(delta));suffix=tuple(n&((1<<(2*k))-1)for n,k in zip(e.codes,delta))
        wire.extend(_pack(suffix,tuple(2*k for k in delta)));prev=e.depths;codes=e.codes
    return bytes(wire)

def decode_sparse_triangle_stream(wire,*,engine='vectorized'):
    if type(wire)is not bytes or not 7<=len(wire)<=1024 or wire[:4]!=b'GTQ2' or engine not in ('scalar','vectorized'):raise ValueError('bounded sparse triangle stream')
    d,count=wire[4:6]
    if not 1<=d<=64 or not 1<=count<=16:raise ValueError('bounded triangle stream inventory')
    start=6;prev=(0,)*d;codes=(0,)*d;out=[]
    for i in range(count):
        begin=start
        if start>=len(wire):raise ValueError('short triangle prefix header')
        flag=wire[start];start+=1
        if flag<=16:delta=(flag,)*d
        elif flag in (254,255):
            bits=1 if flag==254 else 5;size=(bits*d+7)//8
            if start+size>len(wire):raise ValueError('short triangle delta header')
            delta=_unpack(wire[start:start+size],(bits,)*d);start+=size
        elif flag==253:
            if start>=len(wire):raise ValueError('short sparse delta count')
            n=wire[start];start+=1
            if not 1<=n<=d:raise ValueError('bounded sparse delta count')
            size=(11*n+7)//8
            if start+size>len(wire):raise ValueError('short sparse delta entries')
            entries=_unpack(wire[start:start+size],(6,5)*n);start+=size
            delta_=[0]*d;last=-1
            for index,value in zip(entries[::2],entries[1::2]):
                if not last<index<d or not 1<=value<=16:raise ValueError('canonical sparse delta order/value')
                delta_[index]=value;last=index
            delta=tuple(delta_)
        else:raise ValueError('unsupported triangle header')
        if max(delta)>16 or wire[begin:start]!=_header(delta):raise ValueError('noncanonical triangle delta header')
        depths=tuple(a+b for a,b in zip(prev,delta))
        if max(depths)>16 or(i>0 and not any(delta)):raise ValueError('non-nested triangle depths')
        size=(2*sum(delta)+7)//8
        if start+size>len(wire):raise ValueError('short triangle suffix')
        suffix=_unpack(wire[start:start+size],tuple(2*k for k in delta));start+=size
        codes=tuple((a<<(2*k))|v for a,k,v in zip(codes,delta,suffix))
        out.append(TriangleEnvelope(depths,codes,engine=engine));prev=depths
    if start!=len(wire):raise ValueError('trailing sparse triangle bytes')
    return tuple(out)
