"""Opt-in strict outer-source coverage for HMCE2 scope typing.

The upstream learned envelope grammar remains observational and unchanged.
A recognized assertion embedded in unrecognized exterior bytes cannot
be promoted to a local typing proposal by this companion. This is not a
general syntax parser and cannot infer semantic operators inside opaque text.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from classifier import raw_check
from span_scope import ScopeAtlas, ScopeRow, Span
from multimodal import TypingCore
from scoped_typing import ScopedTyping

_LAYOUT=frozenset(b' \t\r\n')
def need(ok,msg):
    if not ok: raise ValueError(msg)
def source_snapshot(atlas):
    # Models may be plain mutable Python objects; the upstream pin describes
    # original training rows, not later direct edits of patterns/openmap.
    need(type(atlas)is ScopeAtlas and type(atlas.pin)is str and len(atlas.pin)==64,'exact upstream scope model')
    need(type(atlas.patterns)is dict and type(atlas.openmap)is dict and type(atlas.conflicts)is set,'scope model domain')
    need(len(atlas.patterns)<=4096 and len(atlas.openmap)<=4096 and len(atlas.conflicts)<=4096,'bounded scope model inventory')
    p=[];wcount=0
    for k,v in atlas.patterns.items():
        need(type(k)is tuple and len(k)==2 and all(type(b)is bytes and 0<len(b)<=64 for b in k),'exact envelope bytes')
        need(type(v)is tuple and len(v)==2 and type(v[0])is str and type(v[1])is tuple and 0<len(v[1])<=4096 and all(type(w)is str and len(w)==64 for w in v[1]),'scope witnesses')
        wcount+=len(v[1]);need(wcount<=4096,'bounded total scope witness inventory')
        p.append((k[0].hex(),k[1].hex(),v[0],v[1]))
    need(all(type(k)is bytes and type(v)is tuple and v in atlas.patterns and k==v[0] for k,v in atlas.openmap.items()),'actual open map')
    need(all(type(k)is bytes and 0<len(k)<=64 for k in atlas.conflicts),'actual conflicts')
    obj=(atlas.pin,sorted(p),sorted((k.hex(),v[0].hex(),v[1].hex())for k,v in atlas.openmap.items()),sorted(k.hex()for k in atlas.conflicts))
    return sha256(json.dumps(obj,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()

def qualified_rows(rows):
    # Bound before copying/iteration. Exact duplicate bytes across fit/cal
    # are not independent lexical calibration, even under declared different
    # groups; this intentionally conservative view does not authenticate groups.
    need(type(rows) in (tuple,list) and 1<=len(rows)<=4096,'bounded concrete scope source collection')
    out=tuple(rows);split={}
    for row in out:
        need(type(row)is ScopeRow,'exact original scope row')
        row.validate()
        h=sha256(row.raw).hexdigest()
        need(split.setdefault(h,row.split)==row.split,'identical raw lexical source in fit and calibration')
    return out

def outer_coverage(raw,compiled):
    raw_check(raw)
    need(type(compiled)is dict and compiled.get('raw_sha256')==sha256(raw).hexdigest() and not compiled.get('authority') and not compiled.get('execution_permitted'),'actual scope result')
    if compiled.get('status')!='candidate':return (),()
    spans=compiled.get('spans')
    need(type(spans)is tuple and 0<len(spans)<=len(raw),'bounded actual spans')
    roots=[];prior={};stack=[]
    for x in spans:
        need(type(x)is Span and all(type(i)is int for i in (x.start,x.content_start,x.content_end,x.end)) and 0<=x.start<x.content_start<x.content_end<x.end<=len(raw),'valid span geometry')
        need(x.start not in prior and (not prior or x.start>next(reversed(prior))),'ordered unique source coordinates')
        while stack and x.start>=stack[-1].end:stack.pop()
        if stack:
            p=stack[-1];need(x.parent_start==p.start and p.content_start<=x.start<x.end<=p.content_end,'strict nested extent')
        else:
            need(x.parent_start is None,'unbound root span')
            roots.append(x)
        stack.append(x);prior[x.start]=x
    out=[];pos=0
    for a,b in [(x.start,x.end)for x in roots]+[(len(raw),len(raw))]:
        need(a>=pos,'crossing exterior spans')
        if a>pos and any(c not in _LAYOUT for c in raw[pos:a]):out.append((pos,a,sha256(raw[pos:a]).hexdigest()))
        pos=b
    return tuple((x.start,x.end)for x in roots),tuple(out)

@dataclass(frozen=True)
class StrictScopeReceipt:
    status:str
    raw_sha:str
    model_pin:str
    scope_structure_sha:str
    typing_pin:str
    covered_roots:tuple
    uncovered_ranges:tuple
    proposal:object
    # Even covered outer grammar cannot establish arbitrary internal meaning.
    inner_semantics_verified:bool=False
    authority:bool=False
    execution_permitted:bool=False

class StrictScopedTyping:
    def __init__(self,scope,typing):
        need(type(scope)is ScopeAtlas and type(typing)is TypingCore,'exact original models')
        self._scope=scope;self._typing=typing
        self._scope_sha=source_snapshot(scope)
    @classmethod
    def from_rows(cls,rows,typing):
        return cls(ScopeAtlas(qualified_rows(rows)),typing)
    def classify(self,raw,scope,occurrence):
        raw_check(raw)
        need(type(scope)is str and 0<len(scope)<=256 and type(occurrence)is str and 0<len(occurrence)<=256,'bounded occurrence namespace')
        need(source_snapshot(self._scope)==self._scope_sha,'scope model changed outside qualified constructor')
        pin=self._typing.pin
        compiled=self._scope.compile(raw);roots,uncovered=outer_coverage(raw,compiled)
        p=None
        if compiled['status']!='candidate':status='scope_'+compiled['status']
        elif uncovered:status='uncovered_exterior'
        else:
            p=ScopedTyping(self._scope,self._typing).classify(raw,scope,occurrence)
            need(p['scope']==compiled and p['typing_pin']==pin and not p['authority']and not p['execution_permitted'],'exact covered proposal')
            status='covered_candidate'
        need(source_snapshot(self._scope)==self._scope_sha and self._typing.pin==pin,'model changed during observation')
        return StrictScopeReceipt(status,sha256(raw).hexdigest(),compiled['model_pin'],self._scope_sha,pin,roots,uncovered,p)
    def current(self,r,raw,scope,occurrence):
        if type(r)is not StrictScopeReceipt:return False
        try:return r==self.classify(raw,scope,occurrence)
        except (ValueError,TypeError,KeyError):return False
