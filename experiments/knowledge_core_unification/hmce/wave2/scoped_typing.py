"""Composition of learned scope envelopes and local multimodal proposals."""
from dataclasses import dataclass
from classifier import raw_check
from multimodal import View,Packet,TypingCore,Receipt
from span_scope import ScopeAtlas

@dataclass(frozen=True)
class ScopedCell:
    span:object
    status:str
    proposal:Receipt|None
    blocked_by:tuple[str,...]

class ScopedTyping:
    def __init__(self,scope,typing):
        if type(scope) is not ScopeAtlas or type(typing) is not TypingCore:
            raise TypeError("exact experimental owners")
        self.scope,self.typing=scope,typing
    def classify(self,raw,scope,occurrence):
        raw_check(raw);r=self.scope.compile(raw);out=[]
        if r["status"]=="candidate":
            spans={s.start:s for s in r["spans"]}
            for span in r["spans"]:
                p=span;anc=[]
                while p is not None:
                    if p.kind!="asserted":anc.append(p.kind)
                    p=spans.get(p.parent_start) if p.parent_start is not None else None
                if anc:
                    out.append(ScopedCell(span,"scope_withheld",None,tuple(anc)))
                else:
                    # Do not train/score outer text containing nested material:
                    # parent could contain a quote/negative claim. Only locally
                    # closed atomic assertion spans may propose categories.
                    if any(s.parent_start==span.start for s in r["spans"]):
                        out.append(ScopedCell(span,"nested_unresolved",None,()))
                    else:
                        p=Packet(scope,f"{occurrence}:{span.content_start}:{span.content_end}",
                            (View("text",(raw[span.content_start:span.content_end].decode(),)),))
                        out.append(ScopedCell(span,"candidate_only",self.typing.predict(p),()))
        return dict(scope=r,units=tuple(out),typing_pin=self.typing.pin,authority=False,execution_permitted=False)
    def current(self,raw,scope,occurrence,result):return result==self.classify(raw,scope,occurrence)
