"""Finite source-only role/reference witness adapter for G11, no teacher map.
Grammar supplies both literal participant roles and the requested role; this
is NOT autonomously learned role induction. It determines observed ref only.
"""
from __future__ import annotations
import re,hashlib
from dataclasses import dataclass
from source_panel import Source

PATTERNS=tuple(re.compile(x)for x in (
 rb"(?P<context>Dawn) file: (?P<sender>[A-Z][a-z]{1,15}) (?P<sender_mark>sent) a parcel (?P<recipient_mark>to) (?P<recipient>[A-Z][a-z]{1,15})\. Give the (?P<asked>sender|recipient) badge\.",
 rb"(?P<context>Night) file: (?P<recipient>[A-Z][a-z]{1,15}) (?P<recipient_mark>received) a parcel (?P<sender_mark>from) (?P<sender>[A-Z][a-z]{1,15})\. Identify the (?P<asked>sender|recipient) badge\.",
))
ROLES=("sender","recipient")

def req(v,m):
    if not v:raise RuntimeError(m)

@dataclass(frozen=True)
class Frame:
    raw:bytes
    template:int
    participants:tuple
    asked:str
    asked_span:tuple
    context_span:tuple
    def role_participant(self):
        return next(x for x in self.participants if x[0]==self.asked)
    @property
    def key(self):
        # Role is derived only from observed question span; ref from matching
        # observed participant. No target label, hidden fact or response.
        role,ref,_,_=self.role_participant()
        return ("observed_badge_role",role,ref)

def parse(raw):
    if type(raw)is not bytes:raise TypeError("exact observed bytes required")
    for template,p in enumerate(PATTERNS):
        m=p.fullmatch(raw)
        if m is None:continue
        parts=tuple((role,m.group(role).decode("ascii"),m.span(role),m.span(role+"_mark"))for role in ROLES)
        if parts[0][1]==parts[1][1]:return None
        return Frame(raw,template,parts,m.group("asked").decode("ascii"),m.span("asked"),m.span("context"))
    return None

def literal(raw):
    """Exact G11 compatibility: key, selected observed reference span, template."""
    f=parse(raw)
    return None if f is None else (f.key,f.role_participant()[2],f.template)

def source_key(s):
    f=parse(s.raw)
    return None if f is None else f.key

def witness_from_pieces(s,ids,pieces):
    """Independently join all observed literal spans to actual source BPE bytes."""
    req(len(ids)==len(pieces)and b"".join(pieces)==b" "+s.raw,"actual public BPE raw bytes")
    f=parse(s.raw);req(f is not None,"unsupported literal parse")
    offsets=[];n=0
    for i,b in enumerate(pieces):offsets.append((n,n+len(b),i,ids[i]));n+=len(b)
    def span_receipt(span):
        a,b=span
        req(0<=a<b<=len(s.raw),"source span bounds")
        hit=[(i,t)for x,y,i,t in offsets if x<b+1 and y>a+1]
        req(hit,"actual source span BPE overlap")
        return dict(span=[a,b],literal=s.raw[a:b].decode("ascii"),sites=[i for i,t in hit],ids=[t for i,t in hit])
    parts=[dict(role=role,reference=span_receipt(refspan),role_marker=span_receipt(markspan))
           for role,ref,refspan,markspan in f.participants]
    result=span_receipt(f.role_participant()[2])
    result.update(template=f.template,role=f.asked,query=span_receipt(f.asked_span),context=span_receipt(f.context_span),
                  participants=parts,key=list(f.key),raw_sha=hashlib.sha256(s.raw).hexdigest(),
                  authority="literal_supplied_grammar_only_no_teacher")
    return result

def source_bpe(core,s):
    from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
    ids=tuple(core.encode_text(s.prompt))
    pieces=[bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids]
    return ids,witness_from_pieces(s,ids,pieces)

def install(g11):
    # Scoped process-only adapter; donor file stays unmodified.
    g11.literal=literal
    g11.source_key=source_key
    g11.source_bpe=source_bpe
