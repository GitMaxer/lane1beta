"""Compile one source-qualified no-authority profile; raw BPE/role receipts."""
from dataclasses import dataclass
from hashlib import sha256
import sys
from pathlib import Path
import numpy as np
from role_binding import training_atlas,digest
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"wave2"),str(HERE.parent)]
from multimodal import Packet,TypingCore,LABELS
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
from ziwago.core.dendritic_binding import BranchProfile
A="pragmatics.warning";B="role.agent"
def byte_events(core,raw,ids):
    if list(ids)!=core.encode_text(raw):raise ValueError("BPE source mismatch")
    chunks=[bytes(_GPT2_BYTE_DECODER[c] for c in core._id_to_token_raw[t]) for t in ids]
    whole=b"".join(chunks)
    if whole!=b" "+raw.encode():raise ValueError("non-reversible exact source")
    off=-1;events=[]
    for t,b in zip(ids,chunks):
        events.append((int(t),off,off+len(b)));off+=len(b)
    return tuple(events)
@dataclass(frozen=True)
class InputSource:
    scope:str
    occurrence:str
    raw:str
    events:tuple
    packet_pin:str
    revision:int=0
    @property
    def pin(self):return digest([self.scope,self.occurrence,self.raw,self.events,self.packet_pin,self.revision])

class Compiler:
    def __init__(self,model,core,packets):
        self.model=model;self.core=core;self.atlas=training_atlas()
        self.sources={};self.packets=packets
        for txt,p in packets.items():
            src=InputSource(p.scope,p.occurrence,txt,byte_events(core,txt,core.encode_text(txt)),p.pin)
            self.sources[txt]=src
    def compile(self,txt,src=None):
        expected=self.sources.get(txt)
        if expected is None or (src is not None and src is not expected):return None
        p=self.packets[txt]
        if type(p) is not Packet or (p.scope,p.occurrence)!=(expected.scope,expected.occurrence) or p.pin!=expected.packet_pin or expected.events!=byte_events(self.core,txt,self.core.encode_text(txt)):return None
        # Bounded authored scope: these source registration fixtures mark only
        # unnegated direct observations; refuse obvious nonassertive scope.
        # This is deliberately not a general linguistic scope authority.
        import re
        if re.search(r'\b(not|never|perhaps|if|unless)\b|[«»"「」]',txt,re.I):
            return None
        r=self.model.predict(p);views={v.kind:cells for v,(_,cells) in zip(p.views,r.views)}
        def pick(cells,label):return cells[LABELS.index(label)]
        # Choose the admitted nonconflicting concept; no class leakage from
        # source IDs. Role and warning share sensory channels, not identity.
        def sensory(cells):
            cs=[pick(cells,k) for k in (A,B)]
            signed=[c.sign for c in cs if c.sign]
            return signed[0] if len(signed)==1 else 0
        if any(c.status=="conflict" for c in r.cells):return None
        d1=sensory(views.get("text",r.cells));d2=sensory(views.get("sensor",r.cells))
        d3=pick(r.cells,B).sign
        bound=self.atlas.bind(txt);d4=0;role_receipt=None
        if bound is not None:
            role_parts=[]
            for role,a,b in bound["spans"]:
                tokens=[(t,max(a,i),min(b,j)) for t,i,j in expected.events if max(a,i)<min(b,j)]
                exact=b"".join(txt.encode()[i:j] for _,i,j in tokens)==txt.encode()[a:b]
                if not tokens or not exact:raise RuntimeError("role source byte loss")
                role_parts.append(dict(role=role,span=[a,b],byte_intersections=tokens,raw=txt.encode()[a:b].decode()))
            # Actual ordered participant binding. For the amount of modulation
            # use dissimilarity of *observed* participant VSA, never answer IDs.
            parts={x["role"]:x["raw"] for x in role_parts}
            x,y=[self.core.compute_stimulus_vec64(self.core.encode_text(parts[k])).detach().float() for k in ("agent","recipient")]
            similarity=float((x@y)/(x.norm()*y.norm()).clamp_min(1e-9))
            if abs(similarity)<.999:
                d4=bound["direction"]*max(.25,min(1.,(1.-similarity)/2.))
            # If independently learned role sign and span-directed role
            # disagree, withhold BOTH rather than select the desired answer.
            if d3 and d4 and d3*d4<0:d3=d4=0
            role_receipt=dict(parts=role_parts,witnesses=bound["witnesses"],direction=bound["direction"],cosine=similarity)
        d6=pick(r.cells,A).sign
        # Source presence is not truth. No semantic/relational admission =>
        # withhold provenance and continuity too; all channels stay unbound.
        admitted=any((d1,d2,d3,d4,d6))
        # D1 is the exact observed *textual stream* even if the lexical
        # chart abstains. Only another admitted proposal unlocks this
        # structural carrier; presence is not a categorical assertion.
        lexical_d1=d1
        if admitted and not d1:d1=.5
        d5=1 if admitted else 0;d7=1 if admitted else 0
        scores=tuple(map(float,(d1,d2,d3,d4,d5,d6,d7)))
        profile=BranchProfile(expected.pin,digest([self.model.pin,self.atlas.pin]),scores,tuple(s!=0 for s in scores))
        profile.validate()
        return profile,dict(source_pin=expected.pin,scores=scores,known=profile.known,
                  roles=role_receipt,lexical_d1=lexical_d1,packet_pin=p.pin,authority=False)
