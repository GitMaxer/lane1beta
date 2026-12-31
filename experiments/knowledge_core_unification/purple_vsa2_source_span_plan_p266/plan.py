"""Observed byte-span identity, not a vocabulary or semantic classifier."""
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Callable
@dataclass(frozen=True,slots=True)
class Span:
    begin:int
    end:int
    raw:bytes
    ids:tuple[int,...]
    lexical:bool
    content_hint:bool
@dataclass(frozen=True,slots=True)
class SourcePlan:
    tokenizer_pin:str
    input_digest:str
    canonical:bytes
    spans:tuple[Span,...]
    digest:str
    @property
    def ids(self):return tuple(t for span in self.spans for t in span.ids)
    @property
    def whole_content(self):return tuple(t for span in self.spans if span.content_hint for t in span.ids)
    @property
    def lexical(self):return tuple(t for span in self.spans if span.lexical for t in span.ids)

def _encode_digest(pin,raw_sha,canonical,spans):
    serial=[pin,raw_sha,canonical.hex(),[[s.begin,s.end,s.raw.hex(),list(s.ids),s.lexical,s.content_hint] for s in spans]]
    return sha256(json.dumps(serial,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()

def make_plan(text,tokenizer_pin,split:Callable,encode:Callable,expected_ids,stop=()):
    if type(text) is not str or type(tokenizer_pin) is not str or len(tokenizer_pin)!=64 or any(c not in '0123456789abcdef' for c in tokenizer_pin):raise ValueError('bad source or tokenizer pin')
    expected=tuple(expected_ids)
    if any(type(x) is not int or x<0 for x in expected):raise ValueError('invalid observed ids')
    source=text.strip();canonical=(' '+source if source else '').encode('utf-8');raw_sha=sha256(text.encode('utf-8')).hexdigest();spans=[];offset=0
    for piece in split(canonical.decode('utf-8')):
        if not isinstance(piece,str) or not piece:raise ValueError('bad piece')
        raw=piece.encode('utf-8');end=offset+len(raw);ids=tuple(encode(piece))
        if not ids or any(type(x) is not int or x<0 for x in ids) or canonical[offset:end]!=raw:raise ValueError('piece coverage/ids invalid')
        # Hints are conservative surface observations only. Every raw span is kept.
        word=piece.strip();lexical=any(c.isalnum() for c in word);content=lexical and word.casefold() not in stop
        spans.append(Span(offset,end,raw,ids,lexical,content));offset=end
    spans=tuple(spans)
    if offset!=len(canonical) or tuple(t for span in spans for t in span.ids)!=expected:raise ValueError('source and observed ids do not align')
    return SourcePlan(tokenizer_pin,raw_sha,canonical,spans,_encode_digest(tokenizer_pin,raw_sha,canonical,spans))

def verify(plan,text,pin,split,encode,expected_ids,stop=()):
    if type(plan) is not SourcePlan:return False
    try:return plan==make_plan(text,pin,split,encode,expected_ids,stop)
    except (TypeError,ValueError,UnicodeError):return False
