"""N62 exact streaming full identity and structured compact source reissue.

Only an actual newly acquired current batch can enter this private emission
path. No caller-supplied result, source Frame, declaration cache or authority.
The existing N59 full and N60 compact defaults stay unchanged.
"""
from dataclasses import dataclass
from hashlib import sha256
from ..hkb.contract import encode
from .contextual_progressive_advisory import (_actual_contextual_batch,_contextual_shell,_contextual_plan,_MAX_WIRE)
from .compact_contextual_progressive_advisory import _pack_document_with_identity

class _FullStream:
    """Canonical chunk identity, and optional *byte* comparison, not hash-only."""
    def __init__(self,expected=None):
        if expected is not None and(type(expected)is not bytes or not 1<=len(expected)<=_MAX_WIRE):
            raise ValueError('bounded full contextual comparison bytes')
        self._digest=sha256();self.size=0;self.expected=expected;self.equal=True
    def add(self,raw):
        end=self.size+len(raw)
        if end>_MAX_WIRE:raise ValueError('bounded contextual advisory wire')
        if self.expected is not None and self.equal and self.expected[self.size:end]!=raw:self.equal=False
        self._digest.update(raw);self.size=end
    def finish(self):
        return self._digest.hexdigest(),self.size,(self.expected is not None and self.equal and len(self.expected)==self.size)

def _json_native(value,memo):
    """JSON-decoder types without a whole duplicate JSON encode/decode.

    Identity sharing is call-local, exact, and input containers stay rooted
    throughout conversion. No data are changed or inferred.
    """
    t=type(value)
    if t in (dict,list,tuple):
        key=id(value);old=memo.get(key)
        if old is not None:return old
        if t is dict:out={k:_json_native(v,memo)for k,v in value.items()}
        else:out=[_json_native(v,memo)for v in value]
        memo[key]=out;return out
    if value is None or t in (bool,int,float,str):return value
    # Match the numeric subclasses supported by the existing JSON encoder,
    # never silently normalize unsupported array/object types.
    if isinstance(value,float):return float(value)
    if isinstance(value,int):return int(value)
    raise ValueError('unsupported internally produced canonical JSON value')

@dataclass(frozen=True)
class _StructuredContextual:
    doc:dict
    full_sha:str
    full_bytes:int
    matched_full:bool
    declaration_cache_entries:int
    proof_cache_entries:int
    owner:object
    epoch:int

def _issue_structured_current(body,*,contexts,engine,max_reads,expected_full=None):
    rows,result,actual,sharing,owner,epoch=_actual_contextual_batch(body,contexts=contexts,engine=engine,max_reads=max_reads)
    doc=_contextual_shell(contexts,engine,max_reads,rows,result,actual,sharing)
    stream=_FullStream(expected_full);add=stream.add;dm={};pm={}
    # Match contract.encode(sort_keys=True,separators=(',',':'),ensure_ascii=False)
    # exactly, but serialize each plan once and discard its repeated full bytes.
    # All outer and context counters are from the actual batch, known upfront.
    add(b'{')
    for ni,key in enumerate(sorted(doc)):
        if ni:add(b',')
        add(encode(key));add(b':')
        if key!='contexts':
            add(encode(doc[key]));continue
        add(b'[')
        for ci,(row,(c,status,items,*rest))in enumerate(zip(doc['contexts'],rows,strict=True)):
            if ci:add(b',')
            add(b'{')
            for ri,rkey in enumerate(sorted(row)):
                if ri:add(b',')
                add(encode(rkey));add(b':')
                if rkey!='plans':
                    add(encode(row[rkey]));continue
                add(b'[')
                for i,q in enumerate(c.requests):
                    if i:add(b',')
                    plan=_contextual_plan(body,c,q,items[i]if items else None,max_reads,owner,epoch,
                        _structured=True,_decl_memo=dm,_proof_memo=pm)
                    add(encode(plan));row['plans'].append(plan)
                add(b']')
            add(b'}')
        add(b']')
    add(b'}')
    full_sha,full_bytes,matched=stream.finish()
    normalized=_json_native(doc,{})
    if body._owner is not owner or len(body._journal)!=epoch:raise ValueError('source changed during structured contextual advisory')
    return _StructuredContextual(normalized,full_sha,full_bytes,matched,len(dm),len(pm),owner,epoch)

def _compact_structured(current,body):
    if type(current)is not _StructuredContextual or body._owner is not current.owner or len(body._journal)!=current.epoch:
        raise ValueError('source changed during structured contextual compact emission')
    compact=_pack_document_with_identity(current.doc,current.full_sha,current.full_bytes,_known_shared=True)
    if body._owner is not current.owner or len(body._journal)!=current.epoch:
        raise ValueError('source changed during structured contextual compact emission')
    return compact

def issue_structured_compact_contextual_progressive_advisory(body,*,contexts,engine='multi',max_reads=4096):
    current=_issue_structured_current(body,contexts=contexts,engine=engine,max_reads=max_reads)
    return _compact_structured(current,body)
