"""Source-trained bounded participant envelopes, exact UTF-8 input spans.

Roles and requested direction are independent input annotations. No answer
strings or token IDs are used in training. Exact registered patterns only,
not a general natural-language parser; unknown and ambiguous forms withhold.
"""
from dataclasses import dataclass
from collections import defaultdict
from hashlib import sha256
import re,json
def digest(x):return sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()
ROLES=("agent","object","recipient")
@dataclass(frozen=True)
class RoleRow:
    group:str
    split:str
    raw:str
    spans:tuple[tuple[str,int,int],...]
    direction:int
    def pattern(self):
        if self.split not in ("fit","cal") or type(self.direction) is not int or self.direction not in (-1,1) or tuple(sorted(r for r,a,b in self.spans))!=tuple(sorted(ROLES)):
            raise ValueError("role annotation")
        raw=self.raw.encode();last=0;parts=[]
        for r,a,b in sorted(self.spans,key=lambda t:t[1]):
            if not last<=a<b<=len(raw):raise ValueError("overlapping role spans")
            literal=raw[last:a].decode();value=raw[a:b].decode()
            if not re.fullmatch(r"[\w -]{1,48}",value):raise ValueError("bounded participant/object")
            parts.append((literal,r));last=b
        return tuple(parts),raw[last:].decode()
    @property
    def pin(self):return digest([self.group,self.split,self.raw,self.spans,self.direction])

class RoleAtlas:
    def __init__(self,rows):
        buckets=defaultdict(list);groups={}
        for r in rows:
            if type(r) is not RoleRow or groups.setdefault(r.group,r.split)!=r.split:raise ValueError("annotation split")
            buckets[r.pattern()].append(r)
        self.rules=[]
        for (parts,end),rr in sorted(buckets.items()):
            if len({r.direction for r in rr})!=1 or any(len({r.group for r in rr if r.split==s})<2 for s in ("fit","cal")):continue
            patt="".join(re.escape(l)+rf"(?P<{role}>[\w -]{{1,48}}?)" for l,role in parts)+re.escape(end)
            self.rules.append((re.compile(patt),rr[0].direction,tuple(sorted(r.pin for r in rr))))
        self.pin=digest([r.pin for _,rr in sorted(buckets.items()) for r in rr])
    def bind(self,raw):
        if type(raw) is not str or len(raw.encode())>4096:raise ValueError("bounded exact text")
        found=[]
        for patt,d,pins in self.rules:
            m=patt.fullmatch(raw)
            if m:
                spans=tuple((role,len(raw[:m.start(role)].encode()),len(raw[:m.end(role)].encode())) for role in ROLES)
                found.append(dict(direction=d,spans=spans,witnesses=pins))
        if len(found)!=1:return None
        f=found[0]
        if any(raw.encode()[a:b].decode().strip()!=raw.encode()[a:b].decode() for _,a,b in f["spans"]):return None
        return f

def training_atlas():
    rows=[]
    # Distinct groups and literal participants, independently labelled roles.
    for i,(agent,obj,rec) in enumerate((("Mira","card","Ben"),("Ivo","book","Rita"),("Lena","cup","Noel"),("Tara","letter","Zed"))):
        for direction in (-1,1):
            for form in (0,1):
                if form==0:
                    q="Who gave it?" if direction==1 else "Who received it?"
                    raw=f"{agent} passed a {obj} to {rec}. {q}"
                else:
                    q="Identify the giver." if direction==1 else "Identify the recipient."
                    raw=f"A {obj} left {agent} for {rec}. {q}"
                bb=raw.encode();sp=tuple((r,bb.index(v.encode()),bb.index(v.encode())+len(v.encode())) for r,v in zip(ROLES,(agent,obj,rec)))
                rows.append(RoleRow(f"{i}/{direction}/{form}","fit" if i<2 else "cal",raw,sp,direction))
    return RoleAtlas(rows)
