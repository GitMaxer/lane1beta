"""Exact bounded canonical multi-root seal alternative (internal, no authority).

The old positional semantic schema and virtual legacy JSON iterencode
chunk/byte logical work quote are preserved exactly on success. C encodes
bounded rows, lazy array inventories avoid full positional metadata tuple,
16KiB digest buffer batches physical update calls. No wire/sink callback,
partial digest, source identity or native execution. Input is only freshly
qualified typed builder metadata, not arbitrary serialized objects.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from .multi_root_witness_envelope import VERSION,_Cap,_Refuse

CHUNK=16384
# Every single fragment is explicitly bounded by the fixed freshly validated
# schema before encoding: actual text <=256 UTF-8 bytes (worst escaped char
# six ASCII bytes), generations/scope hashes fixed64, FactPin row <=9
# potentially long fields plus two hash fields, guard/path length <=2/4,
# small node children+receipts <=128; larger lists are lazy. Batch sizes:
# 8 long alternative/source strings, 4 text pairs, 8 exact cue hex packets,
# 128 fixed small occurrence rows, 256 small integer route refs. Each stays
# below 16KiB even adversarial escaped valid actual fields. Postencode
# fragment guard is additional defense; accepted output cap checked before
# digest-buffer append. Temporary row+buffer memory is bounded separately,
# not promised <= a tiny caller output byte cap.
FRAGMENT_LIMIT=16384
@dataclass(frozen=True,slots=True)
class StreamSealStats:
    digest_updates:int
    encoded_fragments:int
    max_buffer_bytes:int
    max_fragment_bytes:int
    virtual_legacy_chunks:int
    payload_bytes:int

class _Array:
    __slots__=('n','items')
    def __init__(self,n,items):self.n=n;self.items=items

def _arr(xs,fn=None):
    return _Array(len(xs),iter(xs)if fn is None else(fn(x)for x in xs))

class _BatchArray:
    __slots__=('n','items','group')
    def __init__(self,n,items,group):self.n=n;self.items=items;self.group=group

def _batch(xs,group,fn=None):
    # Fixed per-schema bounded group sizes, not arbitrary opaque payload.
    return _BatchArray(len(xs),iter(xs)if fn is None else(fn(x)for x in xs),group)

def _legacy_chunks(v):
    """Exact pure-Python JSONEncoder.iterencode yields for array-only schema.

    Each nonempty tuple/list contributes len+1 (one prefix+scalar or
    one independent prefix before nested array per child, one final close),
    plus recursive nested array yield counts. Empty array is one yield.
    No dict/float/other object in the canonical selected schema.
    """
    if type(v)in (tuple,list):
        return 1 if not v else len(v)+1+sum(_legacy_chunks(x)for x in v if type(x)in (tuple,list))
    if type(v)in (str,int,bool,type(None)):return 1
    raise _Refuse('noncanonical_stream_fragment_type')

class _Writer:
    def __init__(self,m,cap):
        self.m=m;self.cap=cap;self.hash=sha256();self.buf=bytearray();self.n=0;self.tokens=0
        self.updates=0;self.fragments=0;self.maxbuf=0;self.maxfrag=0
        self.enc=json.JSONEncoder(ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))
    def token(self,n):
        self.m.charge(n);self.tokens+=n
    def flush(self):
        if self.buf:
            self.hash.update(self.buf);self.updates+=1;self.buf.clear()
    def emit(self,raw):
        self.m.charge(len(raw))
        if len(raw)>self.cap-self.n:raise _Cap('multi_root_envelope_payload_bytes')
        if len(raw)>FRAGMENT_LIMIT:raise _Cap('streaming_fragment_cap')
        self.n+=len(raw);self.fragments+=1;self.maxfrag=max(self.maxfrag,len(raw))
        if len(raw)>CHUNK-len(self.buf):
            self.flush()
        self.buf.extend(raw);self.maxbuf=max(self.maxbuf,len(self.buf))
        if len(self.buf)==CHUNK:self.flush()
    def value(self,v,*,nested=False):
        if type(v)is _BatchArray:
            n=v.n;group=v.group
            if type(n)is not int or n<0 or type(group)is not int or not 1<=group<=256:raise _Refuse('invalid_bounded_batch_array')
            self.token(1 if n==0 else n+1)
            if n==0:self.emit(b'[]')
            else:self.emit(b'[')
            count=0;rows=[]
            def packet():
                # Outer brackets/commas are already accounted as the
                # actual lazy array prefix/child tokens. Only nested row
                # token contributions added; bytes exactly same C schema.
                self.token(_legacy_chunks(rows)-len(rows)-1)
                raw=self.enc.encode(rows).encode('utf8')
                self.emit(memoryview(raw)[1:-1])
            for child in v.items:
                if count>=n:raise _Refuse('extra_stream_batch_item')
                if rows==[] and count:self.emit(b',')
                rows.append(child);count+=1
                if len(rows)==group:packet();rows.clear()
            if count!=n:raise _Refuse('missing_stream_batch_item')
            if rows:packet()
            if n:self.emit(b']')
        elif type(v)is _Array:
            # Parent's array charges one prefix for every child, which is
            # combined with a scalar's output but is separate for an array.
            n=v.n
            if type(n)is not int or n<0:raise _Refuse('invalid_lazy_array_length')
            self.token(1 if n==0 else n+1)
            if n==0:self.emit(b'[]')
            else:self.emit(b'[')
            count=0
            for child in v.items:
                if count>=n:raise _Refuse('extra_stream_array_item')
                if count:self.emit(b',')
                self.value(child,nested=True);count+=1
            if count!=n:raise _Refuse('missing_stream_array_item')
            if n:self.emit(b']')
        elif type(v)in (list,tuple):
            # Bounded positional row encoded by the C one-shot encoder.
            self.token(_legacy_chunks(v))
            self.emit(self.enc.encode(v).encode('utf8'))
        elif type(v)in (str,int,bool,type(None)):
            if not nested:self.token(1)
            self.emit(self.enc.encode(v).encode('utf8'))
        else:raise _Refuse('noncanonical_stream_fragment_type')
    def finish(self):
        self.flush()
        return self.hash.hexdigest(),self.n,StreamSealStats(self.updates,self.fragments,self.maxbuf,self.maxfrag,self.tokens,self.n)

def _fact(f):return (f.fact.key,f.domain,f.target_type,f.source_group)
def _decl(d):
    # Source/fit inventories can be large: do not encode one full array.
    return _arr((d.key,d.head,d.path,d.guard,_batch(d.fit_source_groups,8),_batch(d.fit_versions,4)))
def _node(n):
    # Child count is typed rule-path bounded; receipt inventory potentially
    # large, so stream it in fixed bounded rows rather than a whole payload.
    # Common small nodes use the C fast whole-row path.
    if len(n.children)+len(n.receipt_indices)<=128:
        return ((n.claim.subject,n.claim.predicate,n.claim.object),n.rank,n.kind,n.children,n.guard,n.declaration,n.receipt_indices)
    return _arr(((n.claim.subject,n.claim.predicate,n.claim.object),n.rank,n.kind,_arr(n.children),n.guard,n.declaration,_arr(n.receipt_indices)))
def _alt(a):return (a.object,a.status,a.rank)
def _use(u):return (u.ordinal,u.kind,u.node,u.receipt_ordinal,u.fact_index)
def _root(r):
    # Large root inventories explicitly lazy, never a full selected root
    # object or full root proof tree serialized as one temporary string.
    return _arr(((r.query.subject,r.query.predicate,r.query.object),r.status,r.selected,r.selected_status,r.selected_rank,
        _batch(r.alternatives,8,_alt),_batch(r.missing_guards,4),r.cue_index,r.root_node,r.acceptance_group,
        _batch(r.terminal_to_root_link_groups,256),_batch(r.receipt_uses,128,_use)))

def _streaming_seal(snapshot,pin,cues,facts,decls,nodes,roots,m,cap):
    # Exact same canonical array schema as _payload in v1.
    w=_Writer(m,cap)
    w.value(_arr((VERSION,(snapshot.owner,snapshot.generation,snapshot.context,snapshot.scope_version),
        (pin.owner,pin.generation,pin.context,pin.scope_version,pin.catalog_digest,pin.law_count,pin.source_sha256),
        _batch(cues,8,lambda c:c.hex()),_arr(facts,_fact),_arr(decls,_decl),_arr(nodes,_node),_arr(roots,_root))))
    return w.finish()


# Explicit alternative implementation only. Legacy public builder/verifier
# do not import this module. Successful typed envelope and its semantic seal
# and conservative logical quote are identical to the existing v1 schema.
from .multi_root_witness_envelope import (_build_multi_root_envelope,_verify_multi_root_envelope,
    MultiRootEnvelopeBudget,RecursiveBudget,CatalogBudget)

def build_streaming_multi_root_envelope(binding,world,pin,queries,laws,result,*,expected_world,selections,total_work_units,
        budget=RecursiveBudget(),catalog_budget=CatalogBudget(),envelope_budget=MultiRootEnvelopeBudget()):
    return _build_multi_root_envelope(binding,world,pin,queries,laws,result,expected_world=expected_world,selections=selections,total_work_units=total_work_units,
        budget=budget,catalog_budget=catalog_budget,envelope_budget=envelope_budget,_streaming=True)

def verify_streaming_multi_root_envelope(binding,world,pin,queries,laws,result,envelope,*,expected_world,selections,total_work_units,
        budget=RecursiveBudget(),catalog_budget=CatalogBudget(),envelope_budget=MultiRootEnvelopeBudget()):
    return _verify_multi_root_envelope(binding,world,pin,queries,laws,result,envelope,expected_world=expected_world,selections=selections,total_work_units=total_work_units,
        budget=budget,catalog_budget=catalog_budget,envelope_budget=envelope_budget,_streaming=True)
