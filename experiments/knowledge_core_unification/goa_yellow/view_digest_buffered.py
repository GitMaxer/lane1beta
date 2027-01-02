"""Experimental bounded-batch canonical GraphView digest.

Fixed policy uses conservative canonical UTF-8 size estimates from observed
scalar lengths, not actual query bytes/time/ATP. Standard JSON encoding for
small batches; long strings sliced by codepoint and encoded interior pieces.
No whole-view materialization, persistent cache, default or HKB schema change.
"""
from dataclasses import fields
from hashlib import sha256
from json import JSONEncoder
from .extraction import GraphView,EdgeRef,SlotEvidence,SeedHit,ExtractionCost

POLICIES={'64k64':(65536,64),'16k32':(16384,32)}
TYPES=(GraphView,EdgeRef,SlotEvidence,SeedHit,ExtractionCost)
FIXED=(EdgeRef,SeedHit,ExtractionCost)
FIELDS={t:tuple(sorted(f.name for f in fields(t))) for t in TYPES}
KEY_BYTES={k:('"'+k+'"').encode('ascii') for names in FIELDS.values() for k in names}
SCALARS=(str,int,bool,float,type(None))


def _encoder():return JSONEncoder(ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def _bound(x):
    """Conservative canonical UTF-8 bytes for supported scalar.

    One Unicode codepoint: max 6 bytes JSON escape, or ≤4 UTF-8; two quotes.
    Integer decimal digits upper bounded by bit_length//3+3 (incl sign),
    standard finite double's JSON representation <32 bytes. No serialized
    text built just to choose a batch. This is not a Python allocation bound.
    """
    t=type(x)
    if t is str:return 6*len(x)+2
    if t is bool:return 5
    if t is int:return x.bit_length()//3+3
    if t is float:return 32
    if x is None:return 4
    raise TypeError('unsupported graph view scalar')


def _prepare(x):
    t=type(x)
    if t in SCALARS:return x,_bound(x)
    if t in FIXED:
        names=FIELDS[t];d={k:getattr(x,k) for k in names}
        bound=2+max(0,len(names)-1)+sum(len(KEY_BYTES[k])+1+_bound(v) for k,v in d.items())
        return d,bound
    return None


def _scalar(x,enc,cap):
    size=_bound(x)
    if size<=cap:yield enc.encode(x).encode('utf-8');return
    if type(x) is not str:raise ValueError('oversized non-text graph scalar')
    # UTF-8 bound ≤ cap for each encoded slice incl its two quotes. String
    # escaping is codepoint-local in standard ensure_ascii=False JSON. Strip
    # each slice's quotes, preserving exact single-string escaping/order.
    width=(cap-2)//6
    yield b'"'
    for i in range(0,len(x),width):
        b=enc.encode(x[i:i+width]).encode('utf-8')
        yield memoryview(b)[1:-1]
    yield b'"'


def _object(x,enc,cap,rows):
    yield b'{'
    for i,k in enumerate(FIELDS[type(x)]):
        if i:yield b','
        yield KEY_BYTES[k];yield b':'
        yield from _value(getattr(x,k),enc,cap,rows)
    yield b'}'


def _array(xs,enc,cap,rows):
    yield b'[';first=True;batch=[];used=2
    for x in xs:
        prepared=_prepare(x)
        size=prepared[1] if prepared is not None else cap+1
        fits=size+2<=cap
        if batch and (not fits or len(batch)>=rows or used+1+size>cap):
            if not first:yield b','
            # Strip only the outer array brackets in bytes, no interior copy.
            b=enc.encode(batch).encode('utf-8');yield memoryview(b)[1:-1]
            first=False;batch=[];used=2
        if fits:
            if batch:used+=1
            batch.append(prepared[0]);used+=size
        else:
            if not first:yield b','
            yield from _value(x,enc,cap,rows);first=False
    if batch:
        if not first:yield b','
        b=enc.encode(batch).encode('utf-8');yield memoryview(b)[1:-1]
    yield b']'


def _value(x,enc,cap,rows):
    t=type(x)
    if t in SCALARS:yield from _scalar(x,enc,cap)
    elif t is tuple:yield from _array(x,enc,cap,rows)
    elif t in FIXED:
        prepared,size=_prepare(x)
        if size<=cap:yield enc.encode(prepared).encode('utf-8')
        else:yield from _object(x,enc,cap,rows)
    elif t in (GraphView,SlotEvidence):yield from _object(x,enc,cap,rows)
    else:raise TypeError('unsupported graph view field shape')


def canonical_buffered_chunks(view,*,max_batch_bytes=65536,max_batch_rows=64):
    """Canonical UTF-8 byte/memoryview chunks for the exact typed GraphView.

    Fixed shape supported only; unknown fields/types fail closed. Batch estimate
    includes commas/brackets; temp Python text/encoder overhead is not hard
    capped in bytes, but serializer never forms whole-view representation.
    Actual query memory, input Map, hash work and scalar validation unchanged.
    """
    if (type(view) is not GraphView or type(max_batch_bytes) is not int or not 64<=max_batch_bytes<=1<<20
            or type(max_batch_rows) is not int or not 1<=max_batch_rows<=256):raise ValueError('explicit bounded graph view serializer policy required')
    yield from _value(view,_encoder(),max_batch_bytes,max_batch_rows)


def buffered_view_digest(view,policy='64k64'):
    if type(policy) is not str or policy not in POLICIES:raise ValueError('unknown fixed digest buffer policy')
    cap,rows=POLICIES[policy];h=sha256()
    for chunk in canonical_buffered_chunks(view,max_batch_bytes=cap,max_batch_rows=rows):h.update(chunk)
    return h.hexdigest()
