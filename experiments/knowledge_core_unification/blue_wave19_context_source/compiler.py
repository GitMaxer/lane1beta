"""Actual BPE lexical context compiler, explicit grammar only.

Three observable literal marker/value fields derived from independent source
witnesses. The same identity is not overwritten by context; context is a
separate typed coordinate selecting a qualified current source chart.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,re
import numpy as np
from ..blue_wave18_ca3_source_gate.source_compiler import extract as extract_dyad
from ..blue_wave18_ca3_source_gate.gate import require
from ..blue_distributed_tangent.gram_sham import unit
from .authority import issue,issued
ROLES=('module','marker','chamber')

def extract(text,enc,dec):
    xy=extract_dyad(text,enc,dec)
    if xy is None:return None
    ids=tuple(enc(text));decoded=dec(list(ids));ms=list(re.finditer(r'(?<![A-Za-z0-9_])chamber[ \t]+([A-Za-z][A-Za-z0-9_-]*)(?![A-Za-z0-9_-])',decoded,re.IGNORECASE))
    if len(ms)!=1:return None
    m=ms[0];start,end=m.span();prefix=[len(dec(list(ids[:i])))for i in range(len(ids)+1)]
    pos=[i for i in range(len(ids))if prefix[i]<end and prefix[i+1]>start]
    if not pos:return None
    lo,hi=min(pos),max(pos)+1
    if dec(list(ids[lo:hi])).strip().lower()!=m.group().strip().lower():return None
    if any(s['token_span'][1]>lo and hi>s['token_span'][0]for s in xy):return None
    return (*xy,dict(marker='chamber',value=m.group(1).lower(),char_span=(start,end),token_span=(lo,hi),bpe=ids[lo:hi]))

@dataclass(frozen=True)
class Binding:
    marker:str
    literal:str
    category:int
    sources:tuple
@dataclass(frozen=True)
class Compiler:
    bindings:tuple
    source_pin:str
    def digest(self):return sha256(json.dumps(dict(source_pin=self.source_pin,bindings=[vars(b)for b in self.bindings]),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def learn(observed,enc,dec,pin):
    require(type(pin)is str and len(pin)==64,'current source pin')
    obs={};used=set()
    for source,text,visible in observed:
        require(type(source)is str and source and source not in used,'independent source witness');used.add(source)
        require(type(visible)is tuple and len(visible)==3 and all(type(i)is int and 0<=i<3 for i in visible),'observed typed categories')
        spans=extract(text,enc,dec);require(spans is not None,'exact typed source binding')
        for s,v in zip(spans,visible,strict=True):obs.setdefault((s['marker'],s['value']),[]).append((source,v))
    rows=[]
    for (marker,literal),ev in sorted(obs.items()):
        require(len({v for _,v in ev})==1,'conflicting literal provenance')
        if len(ev)>=2:rows.append(Binding(marker,literal,ev[0][1],tuple(sorted(s for s,_ in ev))))
    for role in ROLES:require({b.category for b in rows if b.marker==role}=={0,1,2}and len([b for b in rows if b.marker==role])==3,'complete typed source coverage')
    return issue(Compiler(tuple(rows),pin))
def resolve(compiler,text,enc,dec,current_pin):
    if type(compiler)is not Compiler or not issued(compiler) or compiler.source_pin!=current_pin:return 'stale_source',None,None
    spans=extract(text,enc,dec)
    if spans is None:return 'ambiguous_source',None,None
    table={(b.marker,b.literal):b.category for b in compiler.bindings};k=[]
    for s in spans:
        if (s['marker'],s['value'])not in table:return 'unknown_literal',None,spans
        k.append(table[s['marker'],s['value']])
    return 'observed_source_cue',tuple(k),spans

class Codes:
    """No known prompt list. Both context-specific semantic vectors and the
    wrong-context comparison use current HKB probability, no target IDs.
    """
    def __init__(self,source,compiler,enc,dec,basis,*,rotation=0):
        self.source=source;self.compiler=compiler;self.enc=enc;self.dec=dec;self.basis=basis;self.rotation=rotation;self.receipts=[]
    def visible(self,p):
        if not self.source.model.current(self.source.owner):return None
        status,v,s=resolve(self.compiler,p,self.enc,self.dec,self.source.model.source_pin);return (v,s)if status=='observed_source_cue'else None
    def __contains__(self,p):return type(p)is str and self.visible(p)is not None
    def __getitem__(self,p):
        obs=self.visible(p);require(obs is not None,'source compiler refused')
        (x,y,c),spans=obs;requested=(x,y,c);used=(x,y,(c+self.rotation)%3);p0=self.source.posterior(used);z=unit((p0-1/3)@self.basis)
        self.receipts.append(dict(visible=requested,used=used,spans=spans,posterior=p0.tolist(),source_pin=self.source.model.source_pin))
        return z,z
