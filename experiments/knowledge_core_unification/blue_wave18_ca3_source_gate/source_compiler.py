"""Typed lexical source compiler: no exact prompt inventory and no teacher API.

Learn literal value -> observed factor binding from independent source witnesses.
At read time parse actual BPE-decoded input and recover only explicit local
role-marker/value spans. Reject unknown, duplicate, ambiguous or stale source.
This is a bounded explicit grammar, not learned natural-language role discovery.
"""
from dataclasses import dataclass
from hashlib import sha256
import re,json,weakref
from .gate import require
ROLE_MARKERS=('module','marker')

_ISSUED={}
def _issue(x):
    i=id(x);_ISSUED[i]=(weakref.ref(x,lambda _,i=i:_ISSUED.pop(i,None)),x.digest());return x
def _issued(x):
    r=_ISSUED.get(id(x));return r is not None and r[0]() is x and r[1]==x.digest()

@dataclass(frozen=True)
class Binding:
    marker:str
    value:str
    category:int
    sources:tuple

@dataclass(frozen=True)
class Compiler:
    bindings:tuple
    source_pin:str
    def digest(self):return sha256(json.dumps(dict(pin=self.source_pin,bindings=[vars(b)for b in self.bindings]),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def extract(text,encoder,decoder):
    require(type(text)is str and 0<len(text)<=512,'bounded lexical source')
    ids=tuple(encoder(text));require(0<len(ids)<=2048 and all(type(i)is int and 0<=i<=50256 for i in ids),'actual bounded native BPE IDs')
    decoded=decoder(list(ids));require(decoded.strip()==text.strip(),'exact visible BPE source')
    # Existing role marker must be an explicit word followed by a literal value.
    # No target, role answer, phase, or prompt identity is supplied externally.
    spans=[];prefix=[len(decoder(list(ids[:i])))for i in range(len(ids)+1)]
    for role in ROLE_MARKERS:
        pattern=rf'(?<![A-Za-z0-9_]){role}[ \t]+([A-Za-z][A-Za-z0-9_-]*)(?![A-Za-z0-9_-])'
        matches=list(re.finditer(pattern,decoded,re.IGNORECASE))
        if len(matches)!=1:return None
        m=matches[0];value=m.group(1).lower();start,end=m.span()
        # A BPE token can include leading whitespace; preserve entire actual
        # piece range but certify the exact visible substring separately.
        token_positions=[i for i in range(len(ids))if prefix[i]<end and prefix[i+1]>start]
        if not token_positions:return None
        lo,hi=min(token_positions),max(token_positions)+1
        if not decoder(list(ids[lo:hi])).strip().lower()==m.group().strip().lower():return None
        spans.append(dict(marker=role,value=value,char_span=(start,end),token_span=(lo,hi),bpe=ids[lo:hi]))
    if spans[0]['token_span'][1]>spans[1]['token_span'][0] and spans[1]['token_span'][1]>spans[0]['token_span'][0]:return None
    return tuple(spans)

def learn(observations,encoder,decoder,source_pin,*,minimum=2):
    require(type(source_pin)is str and len(source_pin)==64 and type(minimum)is int and minimum>=2,'source pin and independent witness minimum')
    seen=set();rows={}
    for source,text,visible in observations:
        require(type(source)is str and source and source not in seen,'independent observed source')
        seen.add(source);require(type(visible)is tuple and len(visible)==2 and all(type(v)is int and 0<=v<3 for v in visible),'observed factor values')
        spans=extract(text,encoder,decoder);require(spans is not None,'observed role-bound source span')
        for s,v in zip(spans,visible,strict=True):
            rows.setdefault((s['marker'],s['value']),[]).append((source,v))
    bindings=[]
    for (role,value),ev in sorted(rows.items()):
        require(len({v for _,v in ev})==1,'conflicting observed source binding')
        if len(ev)>=minimum:bindings.append(Binding(role,value,ev[0][1],tuple(sorted(s for s,_ in ev))))
    for role in ROLE_MARKERS:
        rr=[b for b in bindings if b.marker==role]
        require(len(rr)==3 and len({r.category for r in rr})==3,'all independent typed categories bound')
    return _issue(Compiler(tuple(bindings),source_pin))

def resolve(compiler,text,encoder,decoder,current_pin):
    if type(compiler)is not Compiler or not _issued(compiler) or compiler.source_pin!=current_pin:return 'stale_source',None,None
    spans=extract(text,encoder,decoder)
    if spans is None:return 'ambiguous_source',None,None
    table={(b.marker,b.value):b.category for b in compiler.bindings}
    values=[]
    for s in spans:
        if (s['marker'],s['value'])not in table:return 'unknown_literal',None,spans
        values.append(table[s['marker'],s['value']])
    return 'observed_source_cue',tuple(values),spans
