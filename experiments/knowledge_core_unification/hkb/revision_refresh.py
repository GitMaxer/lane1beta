"""Conservative detached revision-aware HKB page refresh.

Track write/revoke and all event variants' addresses pre/post; same membership,
mask and capacity-only layout or full fallback. Exact factual rereads, no cached
approximate decoded values. Single writer, no runtime activation.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from hashlib import sha256
from .body import _id
from .contract import Observation,require
from .joint import factual
from .superposition import Memory,Slot,_build,_directory,_probe

@dataclass(frozen=True)
class RefreshResult:
    memory: Memory
    mode: str
    affected: int
    candidate_fact_reads: int
    rebuilt_pages: int
    reused_pages: int

def _capacity_only(memory):
    """Prove that every existing page split was forced by the dimension budget."""
    slots=tuple(s for p in memory.pages for s in p.slots)
    if not slots:return not memory.pages
    weights=[0]
    for s in slots:weights.append(weights[-1]+4*s.mask.bit_count())
    lengths=[]
    def split(lo,hi):
        if hi-lo>1 and weights[hi]-weights[lo]>memory.width*3//4:
            mid=lo+(hi-lo)//2;split(lo,mid);split(mid,hi)
        else:lengths.append(hi-lo)
    split(0,len(slots))
    return lengths==[len(p.slots) for p in memory.pages]

def _event_keys(body,event_ids,cap):
    if sum(body._counts.get(eid,0) for eid in event_ids)>cap:return None
    found=set()
    for eid in sorted(event_ids):
        view=body._atlas.event(body._owner,eid)
        for _,row in body._members_of(view):
            found.update(body._keys(row))
            if len(found)>cap:return None
    return found

class RevisionMemory:
    """Single writer opt-in. The original Memory API remains authoritative."""
    def __init__(self,memory,*,cap=4096):
        require(type(memory) is Memory and memory.current() and memory.content_current(),"current memory required")
        require(type(cap) is int and 1<=cap<=4096,"revision tracking cap")
        self._memory=memory;self._cap=cap;self._epoch=memory.epoch
        self._pending=set();self._tracked=True
    @classmethod
    def fork_same_generation(cls,memory,body,*,cap=4096):
        """Rebind validated immutable pages to a canonical independent copy.
        
        The old owner is not mutated. Exact journal parity is required before
        any tracked writes; neither namespace equality nor a caller-provided
        changed-key list is sufficient.
        """
        require(type(memory) is Memory and memory.current() and memory.content_current()
                and type(body) is type(memory.owner)
                and memory.owner.dumps()==body.dumps()
                and memory.epoch==body._atlas.epoch,"canonical owner generation required")
        return cls(replace(memory,owner=body),cap=cap)

    def share_tracking_from(self,primary):
        """Same staged body, same pre-mutation generation, one private writer."""
        require(type(primary) is RevisionMemory and primary.body is self.body
                and primary.memory.epoch==self.memory.epoch
                and primary._cap==self._cap and self._epoch==self.memory.epoch
                and not self._pending and self._tracked
                and primary._epoch==self.body._atlas.epoch,"incompatible tracked fork")
        self._epoch=primary._epoch
        self._tracked=primary._tracked
        self._pending=set(primary._pending)

    @property
    def memory(self):return self._memory
    @property
    def body(self):return self.memory.owner
    def _distrust(self):self._tracked=False;self._pending.clear()
    def _mutate(self,rows,action):
        b=self.body;before=b._atlas.epoch
        if before!=self._epoch:self._distrust()
        ids={_id(row.scope,row.event) for row in rows}
        keys=_event_keys(b,ids,self._cap) if self._tracked else None
        if keys is not None:keys.update(key for row in rows for key in b._keys(row))
        try:change=action()
        except BaseException:
            if b._atlas.epoch!=before:
                self._distrust();self._epoch=b._atlas.epoch
            raise
        self._epoch=b._atlas.epoch
        if change.operation=="replay" and self._epoch==before:return change
        if keys is None or self._epoch!=before+1:
            self._distrust();return change
        try:
            after=_event_keys(b,ids,self._cap)
            if after is None:self._distrust();return change
            self._pending.update(keys);self._pending.update(after)
            if len(self._pending)>self._cap:self._distrust()
        except BaseException:
            self._distrust()
            raise
        return change
    def write(self,packet,*,expected_prior=None):
        b=self.body;row=Observation.parse(packet,b.parameters)
        prior=b._active.get(row.source);rows=(row,) if prior is None else (prior[1],row)
        return self._mutate(rows,lambda:b.write(packet,expected_prior=expected_prior))
    def revoke(self,receipt):
        b=self.body;old=b._active.get(receipt[0]) if type(receipt) is tuple and len(receipt)==5 else None
        rows=() if old is None else (old[1],)
        return self._mutate(rows,lambda:b.revoke(receipt))
    def refresh(self):
        m,b=self.memory,self.body;epoch=b._atlas.epoch
        if epoch!=self._epoch:self._distrust()
        affected=len(self._pending);intact=m.content_current()
        if m.current() and intact:
            self._pending.clear();self._tracked,self._epoch=True,epoch
            return RefreshResult(m,"unchanged",affected,0,0,len(m.pages))
        facts_cache={}
        def read(key):
            if key not in facts_cache:facts_cache[key]=factual(b,_probe(key))
            return facts_cache[key]
        result=None
        if self._tracked and intact and _capacity_only(m):
            lookup={};canonical=True;last=None
            for i,page in enumerate(m.pages):
                for slot in page.slots:
                    if last is not None and not last<slot.key:canonical=False
                    lookup[slot.key]=(i,slot);last=slot.key
            if canonical:
                changed_pages,targets=set(),set()
                for prefix in sorted(self._pending):
                    pred,role=prefix[3:5]
                    if pred not in m.predicates:continue
                    left,right=b.roles[pred]
                    key=prefix+(right if role==left else left,)
                    targets.add(key);facts=read(key);old=lookup.get(key)
                    if bool(old)!=bool(facts.paired.rows) or (old and old[1].mask!=facts.paired.mask):
                        canonical=False;break
                    if old and Slot.from_facts(key,facts)!=old[1]:changed_pages.add(old[0])
                if canonical and len(facts_cache)+sum(slot.key not in facts_cache
                        for i in changed_pages for slot in m.pages[i].slots)>self._cap:
                    canonical=False
                pages=list(m.pages)
                if canonical:
                    for i in sorted(changed_pages):
                        old_page=m.pages[i];items=[]
                        for slot in old_page.slots:
                            f=read(slot.key)
                            if f.paired.mask!=slot.mask:canonical=False;break
                            new=Slot.from_facts(slot.key,f)
                            if slot.key not in targets and new!=slot:canonical=False;break
                            items.append((new,f.paired))
                        if not canonical:break
                        built=_build(items,m.width,m.seed,{old_page.slots:old_page})
                        if len(built)!=1:canonical=False;break
                        pages[i]=built[0]
                    if canonical:
                        pages=tuple(pages);digest=sha256(_directory(b,m.predicates,m.width,m.seed,pages))
                        for page in pages:digest.update(page.signal)
                        if b._atlas.epoch==epoch:
                            result=Memory(b,m.predicates,m.width,m.seed,epoch,pages,digest.hexdigest())
        mode="incremental"
        if result is None:
            mode="full"
            result=m.refresh() if intact else Memory.acquire(b,m.predicates,width=m.width,seed=m.seed)
        old_ids={id(old) for old in m.pages};reused=sum(id(p) in old_ids for p in result.pages)
        self._memory=result;self._pending.clear();self._tracked,self._epoch=True,result.epoch
        return RefreshResult(result,mode,affected,len(facts_cache),len(result.pages)-reused,reused)
