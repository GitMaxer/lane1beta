"""Prospective eleven-identity / ten-context sequential source fixture.

Source declarations contain only cue and context. Independent annotated
facts qualify slots; the supervised ledger alone derives the answer.
"""
from collections import defaultdict
from dataclasses import dataclass
import panel as rp

NAMES=("Mia","Ada","Eve","Ivy","Leo","Tom","Sam","Max","Ben","Ann","Bob")
CONTEXTS=("north archive","east archive","south archive","west archive","central archive","upper archive","lower archive","harbor archive","garden archive","river archive")
STEPS=(1,-1,2,-2,3,-3,4,-4,5,-5)
SEEDS=(3671,3691,3701)
def require(x,m):
    if not x: raise ValueError(m)

@dataclass(frozen=True)
class Fact:
    source_id:str
    group:str
    raw:bytes
    giver:rp.Span
    receiver:rp.Span
    context:rp.Span
    def validate(self):
        require(bool(self.source_id) and bool(self.group) and type(self.raw)is bytes and 0<len(self.raw)<=1024,"bounded actual fact source")
        require((self.giver.role,self.receiver.role,self.context.role)==("giver","receiver","context"),"fact roles")
        require(self.giver.literal in NAMES and self.receiver.literal in NAMES and self.giver.literal!=self.receiver.literal and self.context.literal in CONTEXTS,"observed distinct fact entities")
        end=0
        for span in sorted((self.giver,self.receiver,self.context),key=lambda s:s.start):
            require(end<=span.start<span.end<=len(self.raw) and self.raw[span.start:span.end].decode()==span.literal,"exact raw fact spans")
            end=span.end

def facts():
    out=[]
    for c,step in zip(CONTEXTS,STEPS):
        for i,g in enumerate(NAMES):
            r=NAMES[(i+step)%len(NAMES)]
            for j in (0,1):
                if j==0:
                    parts=((None,"At "),("context",c),(None,", "),("giver",g),(None," handed a docket to "),("receiver",r),(None,"."))
                else:
                    parts=(("receiver",r),(None," received a docket from "),("giver",g),(None," at "),("context",c),(None,"."))
                raw,s=rp._assemble(parts)
                f=Fact(f"Q10-fact-{c}-{i}-{j}",f"source-group-{j}",raw,s["giver"],s["receiver"],s["context"]);f.validate();out.append(f)
    return tuple(out)

def queries():
    out=[]
    for ci,c in enumerate(CONTEXTS):
        for i,n in enumerate(NAMES):
            for w in ((ci+i)%2,2):
                out.append(rp._query(f"{'train' if w<2 else 'held'}-{ci}-{i}-giver"+(f"-{w}"if w<2 else ""),c,n,"giver","partner","train"if w<2 else "held_wrapper",w))
    out.extend((
        rp._query("neg-eleventh","desert archive","Mia","giver","partner","negative",2,"witnessed"),
        rp._query("neg-person",CONTEXTS[0],"Zoe","giver","partner","negative",2,"unknown_identity"),
        rp._query("neg-ambiguous","north or east archive","Mia","giver","partner","negative",2,"ambiguous_context"),
        rp._query("neg-negated",CONTEXTS[0],"Mia","giver","negated","negative",3,"negated"),
        rp._query("neg-missing",CONTEXTS[0],"Mia","giver","two_hop","negative",3,"witnessed"),
    ))
    require(len(out)==225 and len({q.source_id for q in out})==len({q.raw for q in out})==225,"fixed source inventory")
    return tuple(out)

def schedule(events,wave):
    require(type(wave)is int and 1<=wave<=15,"fifteen fixed waves")
    phase=(wave-1)//3
    a=[q for q in events if q.split=="train" and CONTEXTS.index(q.context.literal)//2==phase]
    require(len(a)==22,"22 distinct lessons per phase wave")
    # Interleave two contexts, then rotate order without outcome dependence.
    a=sorted(a,key=lambda q:(q.cue.literal,q.wrapper,CONTEXTS.index(q.context.literal)))
    off=(5*wave)%len(a)
    return a[off:]+a[:off]

def teacher(events,witnesses):
    data=defaultdict(lambda:defaultdict(set))
    for f in witnesses:
        f.validate();data[(f.context.literal,f.giver.literal)][f.receiver.literal].add((f.group,f.source_id,f.raw))
    results={}
    for q in events:
        if q.source_status!="witnessed" or q.operation!="partner": results[q.source_id]=None;continue
        row=data.get((q.context.literal,q.cue.literal),{})
        answer=None
        if len(row)==1:
            k,proof=next(iter(row.items()))
            if any(a[0]!=b[0] and a[1]!=b[1] and a[2]!=b[2] for a in proof for b in proof):answer=k
        results[q.source_id]=answer
    return results

def freeze(core,events,witnesses):
    truth=teacher(events,witnesses);rows=[]
    require(len({tuple(core.encode_text(n)) for n in NAMES})==11 and all(len(core.encode_text(n))==1 for n in NAMES),"eleven distinct native BPE identities")
    for e in events:
        y=truth[e.source_id];p=tuple(core.encode_text(e.prompt));out=tuple(core.encode_text(y))if y else ()
        require(p and 50256 not in p and ((y is None)==(e.split=="negative")) and (y is None or len(out)==1 and y.encode() not in e.raw and out[0]not in p),"answer-free original BPE query")
        rows.append(dict(key=e.source_id,prompt=e.prompt,prompt_ids=p,response=y,response_ids=out,split=e.split,word=y,source_role=e.cue.role,template=e.wrapper))
    require(len({x["prompt_ids"] for x in rows})==225,"unique actual full source BPE")
    return rows
