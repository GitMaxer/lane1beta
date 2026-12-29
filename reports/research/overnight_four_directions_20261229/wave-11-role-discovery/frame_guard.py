"""Experimental ordered, occurrence-specific evidence. Not semantic equivalence.
Only accepted, complete training pairs enter the ledger. A query never writes it.
"""
import hashlib,json,re
from collections import defaultdict
from dataclasses import dataclass

def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def tokens(text):
    return tuple((m.group(),m.start(),m.end()) for m in re.finditer(r'\w+|[^\w\s]',text,re.UNICODE))

def words(text):
    return tuple(x[0] for x in tokens(text))

def eligible(t):
    return any(c.isalpha() for c in t) and t.isalnum()

def near(w,i):
    return {d:w[i+d] for d in (-2,-1,1,2) if 0<=i+d<len(w)}

@dataclass(frozen=True)
class Evidence:
    occurrence:str
    prompt:str
    response:str

class FrameGuard:
    def __init__(self,capacity=512):
        if capacity<1:raise ValueError('capacity')
        self.capacity=capacity
        self.rows=[]
        self.ids=set()
    def observe(self,occurrence,prompt,response):
        if not occurrence or occurrence in self.ids:raise ValueError('duplicate occurrence')
        self.rows.append(Evidence(occurrence,prompt,response))
        self.ids.add(occurrence)
        # Entire retained observation is the owner, not stale auxiliary shards.
        if len(self.rows)>self.capacity:
            self.ids.remove(self.rows.pop(0).occurrence)
    def state(self):
        return digest([vars(x) for x in self.rows])
    def analyze(self,text):
        ts=tokens(text);q=tuple(t[0] for t in ts)
        before=self.state()
        report={'source_sha256':hashlib.sha256(text.encode()).hexdigest(),
                'ledger_sha256':before,'bindings':{},'witnesses':[],'reason':'no_frame'}
        # A known full canonical prompt with corroborating answer must not be re-routed.
        if any(words(r.prompt)==q and any(eligible(t) and t in words(r.response) for t in q) for r in self.rows):
            report['reason']='exact_observed_schema';return report
        candidates=defaultdict(list)
        for r in self.rows:
            src=words(r.prompt);rsp=words(r.response)
            if len(src)!=len(q):continue
            diff=[i for i,(l,v) in enumerate(zip(src,q)) if l!=v]
            if len(diff)!=1:continue
            i=diff[0];canon=src[i];fill=q[i]
            if (not eligible(canon) or not eligible(fill) or src.count(canon)!=1 or rsp.count(canon)!=1
                or sum(x.lower()==fill.lower() for x in q)!=1
                or any(x.lower()==canon.lower() for x in q)):continue
            ctx=near(q,i)
            if -1 not in ctx or 1 not in ctx:continue
            # One independent observed filler occurrence as a local ordered witness.
            supports=[]
            for s in self.rows:
                if s.occurrence==r.occurrence or s.prompt==r.prompt:continue
                for field in ('prompt','response'):
                    observed=words(getattr(s,field))
                    for p,v in enumerate(observed):
                        if v!=fill:continue
                        c=near(observed,p)
                        if all(c.get(d)==ctx[d] for d in (-1,1)):
                            supports.append((s.occurrence,field,p))
            if supports:
                candidates[(canon,fill,i)].append({'schema':r.occurrence,'support':sorted(set(supports))})
        if len(candidates)!=1:
            report['reason']='ambiguous' if candidates else 'no_supported_frame'
            report['candidates']=[list(x) for x in sorted(candidates)]
            return report
        (canon,fill,i),witnesses=next(iter(candidates.items()))
        _,start,end=ts[i]
        b0,b1=len(text[:start].encode()),len(text[:end].encode())
        report.update(bindings={canon:fill},witnesses=witnesses,reason='unique_ordered_witness',
            span=[b0,b1],surface=text[start:end],canonical=text[:start]+canon+text[end:])
        assert self.state()==before
        return report
    def verify(self,text,receipt):
        return self.analyze(text)==receipt
