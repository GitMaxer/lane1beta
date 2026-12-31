"""M370 exact in-memory detached M fork for optimistic staged updates.
Share only read-only geometry and immutable source packets/records under
owner scope; copy source container/field/count state, discard derived
query caches. Strict known attribute schema refuses unreviewed changes.
Not a durable snapshot, native runtime clone, or hostile-write protection.
"""
from threading import RLock
from copy import deepcopy
from collections import Counter
import numpy as np
from .corpus_context_bank import ContextBank,Packet,PackedPacket
from .packed_context_projection import PackedBipolarProjection
from .context_composer import ContextComposer
from .typed_semantic_microzone import RelationSource
from .typed_relation_composition import TypedRelationComposition
from .typed_source_journal import TypedSourceJournal
from .lexical_sense_authority import LexicalSenseAuthority,SenseRecord
from .lexical_merkle_index import LexicalMerkleIndex
from .knowledge_bundle import BundleOwners
def _schema(x,names):
    if set(x.__dict__)!=set(names.split()):raise ValueError('unreviewed detached owner schema')
def _corpus(b):
    _schema(b,'_lock _keys _projection n _radius _exponent _shift _cos _margin _min_sources _fit _support _content_pins _proof _retired _blocked _generation _issued _prior _counts _fields _geometry _pin')
    if any(v.flags.writeable for v in (b._keys,b._prior)) or (type(b._projection)is not PackedBipolarProjection and b._projection.flags.writeable) or any(type(p) not in (Packet,PackedPacket) for p in list(b._fit.values())+list(b._support.values())):raise ValueError('immutable pinned corpus geometry required')
    q=object.__new__(ContextBank)
    for k in ('_keys','_projection','n','_radius','_exponent','_shift','_cos','_margin','_min_sources','_blocked','_generation','_prior','_geometry','_pin'):setattr(q,k,getattr(b,k))
    q._lock=RLock();q._fit=dict(b._fit);q._support=dict(b._support);q._content_pins=dict(b._content_pins);q._proof=[set(x) for x in b._proof];q._retired=set(b._retired);q._issued={};q._counts=b._counts.copy();q._fields=b._fields.copy()
    if q.diagnostic_state()!=b.diagnostic_state() or q._make_pin()!=b.pin():raise ValueError('inexact corpus fork')
    return q
def _typed(j):
    _schema(j,'_lock _initial _ops _config owner _initial_pin _last')
    o=j.owner;_schema(o,'atlas widths split_fallback prepared_prefix shard_fallback _shards _sources _retired _source_history _hypernym_degree _zones _cache _lock _pin')
    if o.pin()!=j._last or any(type(s)is not RelationSource for s in o._sources.values()):raise ValueError('current immutable typed source inventory')
    q=object.__new__(TypedRelationComposition)
    for k in ('atlas','widths','split_fallback','prepared_prefix','shard_fallback','_pin'):setattr(q,k,getattr(o,k))
    q._lock=RLock();q._sources=dict(o._sources);q._source_history={k:set(v) for k,v in o._source_history.items()};q._retired={k:set(v) for k,v in o._retired.items()};q._hypernym_degree=None if o._hypernym_degree is None else Counter(o._hypernym_degree);q._zones={};q._shards={};q._cache={}
    z=object.__new__(TypedSourceJournal);z._lock=RLock();z._initial=j._initial;z._ops=deepcopy(j._ops);z._config=dict(j._config);z.owner=q;z._initial_pin=j._initial_pin;z._last=j._last
    return z
def _lexical(l,b,c):
    _schema(l,'base composer atlas _encoder _lock _records _members _retired _source_versions _compiled _decoded _gloss _generation _merkle _pin')
    if any(type(r)is not SenseRecord for r in l._records.values()):raise ValueError('current immutable lexical records')
    q=object.__new__(LexicalSenseAuthority);q.base=b;q.composer=c;q.atlas=l.atlas;q._encoder=l._encoder;q._lock=RLock();q._records=dict(l._records);q._members={i:set(v) for i,v in l._members.items()};q._retired=set(l._retired);q._source_versions={s:set(v) for s,v in l._source_versions.items()};q._compiled={};q._decoded={};q._gloss={};q._generation=l._generation;q._pin=l._pin
    if l._merkle is None:q._merkle=None
    else:
        o=l._merkle;_schema(o,'size height _defaults _nodes');q._merkle=object.__new__(LexicalMerkleIndex);q._merkle.size=o.size;q._merkle.height=o.height;q._merkle._defaults=list(o._defaults);q._merkle._nodes=dict(o._nodes)
    if q._make_pin()!=l.pin():raise ValueError('inexact lexical source fork')
    return q
def fork_knowledge(owners):
    if type(owners)is not BundleOwners or owners.lexical.base is not owners.corpus or owners.lexical.composer is not owners.composer or owners.lexical.atlas.pin!=owners.typed.owner.atlas.pin:raise ValueError('coherent detached knowledge owners')
    b,c,j,l=owners.corpus,owners.composer,owners.typed,owners.lexical
    with l._lock,b._lock,j._lock,j.owner._lock:
        if not l.current(l.pin()):raise ValueError('stale corpus/lexical generation')
        b2=_corpus(b);c2=ContextComposer(b2,c._weights,width=c.width,block_size=c.block_size,prepared=c.prepared)
        if c2.coordinate_pin!=c.coordinate_pin:raise ValueError('inexact composer fork')
        return BundleOwners(b2,c2,_typed(j),_lexical(l,b2,c2))
