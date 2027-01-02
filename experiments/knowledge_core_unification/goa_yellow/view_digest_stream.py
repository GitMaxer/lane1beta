"""Optional internal GraphView digest serializers (unchanged canonical JSON).

No HKB schema/hash/receipt change and no default substitution. For the actual
immutable current GraphView shape: standard JSON escaping, float formatting,
UTF-8, sorted fields, compact separators, allow_nan=False. Streaming avoids
whole-view text/UTF-8 allocation, not arbitrary single-identifier allocation.
"""
from dataclasses import asdict,fields
from hashlib import sha256
from json import JSONEncoder
from .extraction import GraphView,EdgeRef,SlotEvidence,SeedHit,ExtractionCost

TYPES=(GraphView,EdgeRef,SlotEvidence,SeedHit,ExtractionCost)
_FIELDS={t:tuple(sorted(f.name for f in fields(t))) for t in TYPES}
_SCALARS=(str,int,bool,float,type(None))
MODES=('asdict_iter','lazy_fields','record_chunks')


def _encoder(default=None):
    return JSONEncoder(ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False,default=default)


def _shallow(obj):
    names=_FIELDS.get(type(obj))
    if names is None:raise TypeError('unsupported graph view field object')
    return {name:getattr(obj,name) for name in names}


def _record_chunks(obj,enc):
    typ=type(obj)
    if typ in (EdgeRef,SeedHit,ExtractionCost):
        # Fixed scalar record, use the standard C JSON encoder for one row.
        d=_shallow(obj)
        if any(type(x) not in _SCALARS for x in d.values()):raise TypeError('non-scalar graph row field')
        yield enc.encode(d)
    elif typ in (GraphView,SlotEvidence):
        # Slot edge_ids may contain thousands of very long names: never dump
        # an entire slot or root object in one allocation. Keys sorted exactly
        # as json.dumps(sort_keys=True); leaves use standard JSON encoder.
        yield '{'
        for i,k in enumerate(_FIELDS[typ]):
            if i:yield ','
            yield enc.encode(k);yield ':'
            yield from _record_chunks(getattr(obj,k),enc)
        yield '}'
    elif typ is tuple:
        yield '['
        for i,x in enumerate(obj):
            if i:yield ','
            yield from _record_chunks(x,enc)
        yield ']'
    elif typ in _SCALARS:yield enc.encode(obj)
    else:raise TypeError('unsupported graph view field shape')


def canonical_view_chunks(view:GraphView,mode='record_chunks'):
    """Yield canonical JSON text chunks, without an aggregate view string.

    This is serialization only, not current-view/proof verification; callers
    retain all existing verifier and authority checks. Intended for exact
    GraphView dataclass and its immutable scalar/tuple fields, not arbitrary
    external objects. Tests may join chunks to verify bytes; production hash
    consumes chunks directly. No digest cache or identifier normalization.
    """
    if type(view) is not GraphView or mode not in MODES:raise ValueError('exact graph view and streaming mode required')
    if mode=='asdict_iter':yield from _encoder().iterencode(asdict(view))
    elif mode=='lazy_fields':yield from _encoder(_shallow).iterencode(view)
    else:yield from _record_chunks(view,_encoder())


def stream_view_digest(view:GraphView,mode='record_chunks'):
    h=sha256()
    for chunk in canonical_view_chunks(view,mode):h.update(chunk.encode('utf-8'))
    return h.hexdigest()
