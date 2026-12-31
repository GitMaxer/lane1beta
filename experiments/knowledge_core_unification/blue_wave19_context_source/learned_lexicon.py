"""Wave19B — induce typed marker/value grammar from observed source witnesses.

No list of role-marker names, factor-to-word map or target token is provided.
For each exact adjacent actual-BPE literal pair, discover a single stable typed
coordinate/category from independent source occurrences; other coordinates
must vary. A marker is admitted only if it binds all three categories on one
axis, with independently attested distinct values. Unknown/ambiguous spans
refuse. This bounded lexical acquisition is not arbitrary semantic parsing.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,re
from ..blue_wave18_ca3_source_gate.gate import require
from .authority import issue,issued

def pairs(text,enc,dec):
    require(type(text)is str and 0<len(text)<=512,'bounded lexical source')
    ids=tuple(enc(text));require(0<len(ids)<=2048 and all(type(i)is int and 0<=i<=50256 for i in ids),'actual bounded native BPE IDs')
    decoded=dec(list(ids));require(decoded.strip()==text.strip(),'exact visible BPE source')
    # Candidate extraction is role agnostic. It requires two adjacent words
    # and exact actual BPE span, not a predeclared role marker string.
    words=list(re.finditer(r'(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9_-]*(?![A-Za-z0-9_-])',decoded))
    prefix=[len(dec(list(ids[:i])))for i in range(len(ids)+1)]
    out=[]
    for a,b in zip(words,words[1:]):
        if not decoded[a.end():b.start()].isspace():continue
        pos=[i for i in range(len(ids))if prefix[i]<b.end()and prefix[i+1]>a.start()]
        if not pos:continue
        lo,hi=min(pos),max(pos)+1
        if dec(list(ids[lo:hi])).strip().lower()!=decoded[a.start():b.end()].strip().lower():continue
        out.append(dict(marker=a.group().lower(),literal=b.group().lower(),char_span=(a.start(),b.end()),token_span=(lo,hi),bpe=ids[lo:hi]))
    return tuple(out)

@dataclass(frozen=True)
class Binding:
    marker:str
    literal:str
    axis:int
    category:int
    sources:tuple
@dataclass(frozen=True)
class Lexicon:
    bindings:tuple
    source_pin:str
    dimensions:int
    def digest(self):return sha256(json.dumps(dict(source_pin=self.source_pin,dimensions=self.dimensions,bindings=[vars(r)for r in self.bindings]),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def learn(observed,enc,dec,pin,*,dimensions=3,minimum=2):
    require(type(pin)is str and len(pin)==64 and type(dimensions)is int and 2<=dimensions<=8 and type(minimum)is int and minimum>=2,'current observed source contract')
    seen=set();ledger={}
    for source,text,visible in observed:
        require(type(source)is str and source and source not in seen,'independent source witness');seen.add(source)
        require(type(visible)is tuple and len(visible)==dimensions and all(type(v)is int and 0<=v<3 for v in visible),'observed typed categories')
        for s in pairs(text,enc,dec):
            k=(s['marker'],s['literal']);ledger.setdefault(k,{})[source]=visible
    candidates={}
    for (m,w),ev in sorted(ledger.items()):
        if len(ev)<minimum:continue
        data=tuple(ev.values());stable=[i for i in range(dimensions)if len({v[i]for v in data})==1]
        # All other coordinates must demonstrably vary; otherwise confounded.
        if len(stable)!=1 or any(len({v[i]for v in data})<2 for i in range(dimensions)if i!=stable[0]):continue
        i=stable[0];candidates.setdefault(m,[]).append(Binding(m,w,i,data[0][i],tuple(sorted(ev))))
    admitted=[]
    for m,rows in sorted(candidates.items()):
        axes={b.axis for b in rows};values={b.category for b in rows}
        if len(axes)!=1 or values!={0,1,2} or len(rows)!=3:continue
        # Same marker must not have a qualified competing typed axis.
        admitted.extend(rows)
    require({b.axis for b in admitted}==set(range(dimensions)),'not all source roles independently acquired')
    return issue(Lexicon(tuple(admitted),pin,dimensions))

def resolve(lex,text,enc,dec,current_pin):
    if type(lex)is not Lexicon or not issued(lex) or lex.source_pin!=current_pin:return 'stale_source',None,None
    table={(b.marker,b.literal):b for b in lex.bindings};markers={b.marker for b in lex.bindings};values={};spans=[]
    for s in pairs(text,enc,dec):
        if s['marker']not in markers:continue
        b=table.get((s['marker'],s['literal']))
        if b is None:return 'unknown_literal',None,None
        if b.axis in values:return 'ambiguous_source',None,None
        values[b.axis]=b.category;spans.append(dict(s,axis=b.axis,category=b.category))
    if set(values)!=set(range(lex.dimensions)):return 'ambiguous_source',None,None
    return 'observed_source_cue',tuple(values[i]for i in range(lex.dimensions)),tuple(sorted(spans,key=lambda s:s['axis']))

from .compiler import Codes
class LearnedCodes(Codes):
    def visible(self,p):
        if not self.source.model.current(self.source.owner):return None
        status,v,s=resolve(self.compiler,p,self.enc,self.dec,self.source.model.source_pin)
        return (v,s) if status=='observed_source_cue' else None
