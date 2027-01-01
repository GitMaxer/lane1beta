"""Bound-complete candidate-only exact reranking under source issuance."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.contract import encode,require
from ..purple_hkb_delta_issuance_jan01.directory import records
from .metric import Search,PARAMS,scores
from .screen import Screen,PAD

@dataclass(frozen=True)
class Decision:
    status:str
    candidate:tuple|None
    epoch:int
    source_seal:str
    generation:str
    request:str
    eligible:int
    decoded:int
    pages:int
    execution_permitted:bool=field(default=False,init=False)

class Staged:
    def __init__(self,issue,cache,geometry=False):
        self.base=Search(issue,cache);self.screen=Screen(issue,256<<10)if geometry else None
    def batch(self,cues,mode,maximum,margin):
        x=self.base.issue;require(1<=len(cues)<=8 and mode in ('relative','nearest'),'bounded staged policy')
        def result(i,status,k=None,eligible=0,decoded=0,pages=0):
            q=cues[i];return Decision(status,k,x.epoch,x.source_seal,x.generation,sha256(encode([q.wire(),mode,maximum,margin,x.epoch,x.source_seal,x.generation])).hexdigest(),eligible,decoded,pages)
        if not x.current():return tuple(result(i,'stale')for i in range(len(cues)))
        inv=records(x.root);lbs=[];invalid=[]
        for i,q in enumerate(cues):
            role=x.gate.owner.roles.get(q.predicate)
            if role is None or (q.role,q.to)not in (role,role[::-1])or not q.field.rows:lbs.append({});invalid.append(i);continue
            r={}
            for k,(mask,_)in inv.items():
                if k[0]==q.scope and k[1]in q.contexts and k[2:5]==(q.time,q.predicate,q.role)and k[6]==q.to:
                    n=(int(mask,16)&q.field.mask).bit_count()
                    if n>=PARAMS['min_overlap']and n/len(q.field.rows)>=PARAMS['min_coverage']:r[k]=max(0.,1-n/len(q.field.rows)-PAD)
            lbs.append(r)
        # Exact source directory is the candidate inventory; geometry bound
        # can tighten the safe mask penalty but cannot remove any slot.
        if self.screen:
            more=self.screen.batch(cues)
            for i,(l,m)in enumerate(zip(lbs,more,strict=True)):
                if i in invalid:continue
                require(l.keys()==m.keys(),'screen omitted candidate')
                for k,v in m.items():l[k]=max(l[k],v[mode])
        eligible=list(map(len,lbs));pending=[dict(r)for r in lbs];known=[{}for _ in cues];pseen=[set()for _ in cues];fields={};done=set()
        while len(done)<len(cues):
            wanted=set()
            for i,rs in enumerate(pending):
                if i in done:continue
                if i in invalid or not rs:done.add(i);continue
                best=min(known[i].values(),default=float('inf'));limit=min(maximum+margin+2e-8,best+margin+2e-8)
                # All remaining competitors certified worse than the
                # candidate threshold and/or uniqueness margin.
                for k in tuple(rs):
                    if rs[k]>limit+2e-8:del rs[k]
                if not rs:done.add(i);continue
                k=min(rs,key=lambda z:(rs[z],z));pid=x.memory._index[k]
                pseen[i].add(pid)
                wanted.update(k for k in rs if x.memory._index[k]==pid and k not in fields)
                # Consume all already verified fields sharing this page.
            required=tuple(sorted(wanted))
            if len(fields)+len(required)>256:return tuple(result(i,'budget')for i in range(len(cues)))
            if required:
                raw=self.base.wh.read_batch(required)if self.base.wh else x.read_batch(required)
                if any(s!='recovered' or f is None for s,f in raw):return tuple(result(i,'interference')for i in range(len(cues)))
                fields.update({k:f for k,(_,f)in zip(required,raw,strict=True)})
            for i,rs in enumerate(pending):
                if i in done:continue
                for k in tuple(rs):
                    if k in fields:
                        sc=scores(cues[i].field,fields[k]);require(sc is not None,'source mask')
                        known[i][k]=sc[mode];del rs[k]
        if not x.current():return tuple(result(i,'stale')for i in range(len(cues)))
        out=[]
        for i,row in enumerate(known):
            r=sorted((v,k)for k,v in row.items());best,k=r[0]if r else(float('inf'),None)
            gap=r[1][0]-best if len(r)>1 else float('inf')
            candidate=k if best+1e-8<maximum and gap>margin+2e-8 else None
            out.append(result(i,'candidate_only'if candidate is not None else 'abstain',candidate,eligible[i],len(row),len({x.memory._index[k]for k in row})))
        return tuple(out)

class MaskAll:
    """Strong exact flat/geometry baseline: single complete batched read
    of every candidate whose mask-only bound can cross the uniqueness
    guard. No repeated smallest-bound page iteration."""
    def __init__(self,issue,cache):self.base=Search(issue,cache)
    def batch(self,cues,mode,maximum,margin):
        x=self.base.issue;require(1<=len(cues)<=8,'bounded batch')
        def result(i,status,k=None,eligible=0,decoded=0,pages=0):
            q=cues[i];return Decision(status,k,x.epoch,x.source_seal,x.generation,sha256(encode([q.wire(),mode,maximum,margin,x.epoch,x.source_seal,x.generation])).hexdigest(),eligible,decoded,pages)
        if not x.current():return tuple(result(i,'stale')for i in range(len(cues)))
        inv=records(x.root);sub=[];counts=[];allk=set()
        for q in cues:
            role=x.gate.owner.roles.get(q.predicate);ks=[];eligible=0
            if role is not None and (q.role,q.to)in(role,role[::-1])and q.field.rows:
                for k,(mask,_)in inv.items():
                    if k[0]==q.scope and k[1]in q.contexts and k[2:5]==(q.time,q.predicate,q.role)and k[6]==q.to:
                        n=(int(mask,16)&q.field.mask).bit_count()
                        if n>=PARAMS['min_overlap']and n/len(q.field.rows)>=PARAMS['min_coverage']:
                            eligible+=1
                            if 1-n/len(q.field.rows)-PAD<=maximum+margin+4e-8:ks.append(k)
            sub.append(tuple(ks));counts.append(eligible);allk.update(ks)
        if len(allk)>256:return tuple(result(i,'budget')for i in range(len(cues)))
        keys=tuple(sorted(allk));raw=(self.base.wh.read_batch(keys)if self.base.wh else x.read_batch(keys))if keys else ()
        if not x.current()or any(s!='recovered' or f is None for s,f in raw):return tuple(result(i,'interference')for i in range(len(cues)))
        fields={k:f for k,(_,f)in zip(keys,raw,strict=True)};out=[]
        for i,ks in enumerate(sub):
            r=sorted((scores(cues[i].field,fields[k])[mode],k)for k in ks);best,k=r[0]if r else(float('inf'),None)
            gap=r[1][0]-best if len(r)>1 else float('inf');candidate=k if best+1e-8<maximum and gap>margin+2e-8 else None
            out.append(result(i,'candidate_only'if candidate is not None else 'abstain',candidate,counts[i],len(ks),len({x.memory._index[k]for k in ks})))
        return tuple(out)
