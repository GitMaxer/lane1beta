"""Detached Purple experiment: systematic level anchors + bound relation facets.

No new source authority; live Atlas evidence supplies each immutable generation.
Existing HKB ReadPlan is deliberately not reused (its layout does not tag codec).
"""
from dataclasses import dataclass, field
from hashlib import sha256
import numpy as np
from .contract import encode, require, name, Query
from .joint import factual
from .superposition import Page, Slot, _probe, _directory, _field, address, values, LIMIT, TOL
from .body import KnowledgeBody
from .affine_capacity import _valid_key


@dataclass(frozen=True)
class HybridPage(Page):
    """Levels live in the first N coordinates; triangle weights remain bound.

    Directory contains no levels or weights. Proof is the existing source pin.
    Keeping direct and distributed channels disjoint removes level/weight crosstalk.
    """
    mode: str = "hybrid"

    def design(self, seed):
        if self.mode == "bound":
            return super().design(seed)
        require(self.mode == "hybrid", "page codec")
        width = len(self.vector)
        n = sum(s.mask.bit_count() for s in self.slots)
        require(n > 0 and n * 4 <= width, 'hybrid page capacity')
        a = np.zeros((width, 4*n), dtype=float)
        a[np.arange(n), np.arange(n)*4+3] = 1.
        offset = 0
        for s in self.slots:
            count = s.mask.bit_count()
            c = s.columns(width, seed)[n:, :]
            for i in range(count):
                j = 4*(offset+i)
                a[n:,j:j+3] = c[:,4*i:4*i+3] * np.sqrt(width/(width-n))
            offset += count
        return a

    def unbind(self, seed):
        if self.mode == "bound":
            return super().unbind(seed)
        n=sum(s.mask.bit_count() for s in self.slots)
        matrix=self.design(seed)
        vector=self.vector
        if not np.all(np.isfinite(vector)):
            return None
        rel=np.arange(4*n)%4!=3
        a=matrix[n:,rel]
        x,_,rank,s=np.linalg.lstsq(a,vector[n:],rcond=1e-12)
        if rank!=a.shape[1] or max(1.,s[0])>LIMIT*min(1.,s[-1]):
            return None
        if np.max(np.abs(a@x-vector[n:]))>TOL:
            return None
        result=np.empty(4*n)
        result[rel]=x
        result[~rel]=vector[:n]
        rows={};start=0
        for slot in self.slots:
            end=start+4*slot.mask.bit_count()
            f=_field(slot,result[start:end])
            if f is None:
                return None
            rows[slot.key]=f
            start=end
        return rows


def _build(items, width, seed, cap, geometry_mode="hybrid"):
    """Split deterministic contiguous halves on capacity or failed joint recovery."""
    slots = tuple(s for s,_ in items)
    n = sum(s.mask.bit_count() for s in slots)
    if n*4 <= width and (n*4 <= cap or len(items) == 1):
        blank = HybridPage(slots, bytes(8*width), geometry_mode)
        signal = blank.design(seed) @ np.concatenate([values(f) for _,f in items])
        page = HybridPage(slots, signal.astype('<f8').tobytes(), geometry_mode)
        result = page.unbind(seed)
        if result is not None and all(np.max(np.abs(values(result[s.key])-values(f))) < TOL for s,f in items):
            return [page]
    if len(items)==1 and n*4<=width:
        # Dense fields may lose rank after systematic row reservation. Keep
        # the known stock codec for that single field, never carry a bad solve.
        slot,f=items[0]
        signal=slot.columns(width,seed)@values(f)
        page=HybridPage(slots,signal.astype('<f8').tobytes(),'bound')
        result=page.unbind(seed)
        if result is not None and np.max(np.abs(values(result[slot.key])-values(f)))<TOL:
            return [page]
    require(len(items) > 1, 'hybrid single field failed')
    cut = len(items)//2
    return _build(items[:cut],width,seed,cap,geometry_mode)+_build(items[cut:],width,seed,cap,geometry_mode)


def _bytes(memory, pages):
    return encode(['hkb.hybrid-level.v1', memory.load_fraction,memory.geometry_mode,[p.mode for p in pages]]) + _directory(memory.owner,memory.predicates,memory.width,memory.seed,pages)


def _digest(memory,pages):
    h=sha256(_bytes(memory,pages))
    for p in pages:
        h.update(p.signal)
    return h.hexdigest()


@dataclass(frozen=True)
class HybridMemory:
    owner: KnowledgeBody
    predicates: tuple
    width: int
    seed: int
    epoch: int
    blocks: tuple
    generation: str
    load_fraction: float = .75
    geometry_mode: str = "hybrid"
    _validated_generation: str = field(default='', init=False, repr=False, compare=False)

    def current(self):
        self.owner._atlas._check(self.owner._owner)
        return self.epoch == self.owner._atlas.epoch

    @classmethod
    def acquire(cls, body, predicates, *, width=256, seed=9413, load_fraction=.75, geometry_mode="hybrid"):
        require(type(body) is KnowledgeBody, 'typed owner')
        require(type(width) is int and width in (256,512), 'hybrid width')
        require(type(seed) is int and 0 <= seed < 2**32, 'binding seed')
        require(type(predicates) is tuple and 0 < len(predicates) <= 32 and len(set(predicates)) == len(predicates) and all(name(p) in body.roles for p in predicates), 'memory predicates')
        require(type(load_fraction) is float and .25 <= load_fraction <= .95, 'hybrid load fraction')
        require(geometry_mode in ('hybrid','bound'), 'explicit page geometry')
        return cls(body,tuple(sorted(predicates)),width,seed,-1,(),'',load_fraction,geometry_mode).refresh()

    def content_current(self):
        try:
            if type(self.blocks) is not tuple:
                return False
            keys=[]
            for p in self.blocks:
                if type(p) is not HybridPage or type(p.signal) is not bytes or len(p.signal)!=self.width*8 or type(p.slots) is not tuple or not p.slots or p.mode not in ("hybrid","bound"):
                    return False
                for s in p.slots:
                    if type(s) is not Slot or not _valid_key(s.key) or type(s.mask) is not int or not 0<s.mask<1<<64 or type(s.proof) is not str or len(s.proof)!=64 or any(c not in "0123456789abcdef" for c in s.proof):
                        return False
                    keys.append(s.key)
            return len(keys)==len(set(keys)) and self.generation == _digest(self,self.blocks)
        except (TypeError, ValueError, OverflowError):
            return False

    def refresh(self):
        require((self.epoch == -1 and not self.blocks and self.generation == '') or (self.epoch >= 0 and self.content_current()), 'corrupt prior hybrid generation')
        if self.current() and self._validated_generation==self.generation:
            return self
        body=self.owner
        epoch=body._atlas.epoch
        items={}
        for prefix in sorted(body._postings):
            pred,role=prefix[3:5]
            if pred not in self.predicates:
                continue
            left,right=body.roles[pred]
            key=prefix+(right if role==left else left,)
            facts=factual(body,_probe(key))
            if facts.paired.rows:
                items[key]=(Slot.from_facts(key,facts),facts.paired)
        all_items=dict(items)
        pages=[]
        cap=int(self.width*self.load_fraction)
        for old in self.blocks if self._validated_generation==self.generation else ():
            still=[items.pop(s.key) for s in old.slots if s.key in items]
            if not still:
                continue
            if tuple(s for s,_ in still)==old.slots:
                pages.append(old)
            else:
                pages.extend(_build(still,self.width,self.seed,cap,self.geometry_mode))
        # New entries are appended, not silently redistributed across old pages.
        # Group related domains so a later targeted invalidation need not rewrite unrelated pages.
        domains={}
        for key,item in items.items():
            domains.setdefault(key[:4],[]).append(item)
        for domain in sorted(domains):
            pending=domains[domain]
            # Fill the most recent matching-domain page if the complete
            # candidate remains within capacity and conditioning. Never
            # touch other domains or move previously admitted addresses.
            candidates=[i for i,p in enumerate(pages) if all(s.key[:4]==domain for s in p.slots)]
            if candidates:
                i=candidates[-1]
                current=[all_items[s.key] for s in pages[i].slots]
                while pending:
                    trial=current+[pending[0]]
                    if sum(s.mask.bit_count()*4 for s,_ in trial)>cap:
                        break
                    built=_build(trial,self.width,self.seed,cap,self.geometry_mode)
                    if len(built)!=1:
                        break
                    current=trial
                    pending=pending[1:]
                    pages[i]=built[0]
            if pending:
                pages.extend(_build(pending,self.width,self.seed,cap,self.geometry_mode))
        pages=tuple(pages)
        result=HybridMemory(body,self.predicates,self.width,self.seed,epoch,pages,_digest(self,pages),self.load_fraction,self.geometry_mode)
        require(body._atlas.epoch==epoch,'concurrent modification')
        object.__setattr__(result,'_validated_generation',result.generation)
        return result

    def recover(self,key):
        if not self.current():
            return 'stale', None
        if not self.content_current() or self._validated_generation!=self.generation:
            return 'interference', None
        if not _valid_key(key):
            return 'missing', None
        for block in self.blocks:
            for slot in block.slots:
                if slot.key!=key:
                    continue
                decoded=block.unbind(self.seed)
                if decoded is None:
                    return 'interference', None
                facts=factual(self.owner,_probe(key))
                if not self.current() or Slot.from_facts(key,facts)!=slot or not facts.paired.rows or np.max(np.abs(values(decoded[key])-values(facts.paired)))>TOL:
                    return 'interference', None
                return 'recovered',decoded[key]
        return 'missing',None

    def read_frame(self, packet):
        """Versioned adapter; direct/relational channels never grant execution.

        Only a single unambiguous exact query is eligible. A missing, stale or
        ambiguous evidence lane carries no payload. Geometry is not confidence.
        """
        q=Query.parse(packet)
        result=dict(version='hkb.hybrid-read.v1',status='uncertain',source=None,
                    generation=self.generation,levels=(),relations=(),
                    confidence=None,execution_permitted=False)
        if q.uncertain or len(q.orientations)!=1:
            return result
        k=address(q)
        status,decoded=self.recover(k)
        result['status']=status
        if status!='recovered':
            return result
        f=factual(self.owner,_probe(k))
        if not self.current() or not f.paired.rows or np.max(np.abs(values(decoded)-values(f.paired)))>TOL:
            result['status']='interference';return result
        result['source']=dict(address=k,pins=f.evidence.pins,proof=Slot.from_facts(k,f).proof)
        result['levels']=tuple((i,level) for i,level,_ in decoded.rows)
        result['relations']=tuple((i,p) for i,_,p in decoded.rows)
        return result

    def allocation(self):
        return dict(codec='hkb.hybrid-level.v1',pages=len(self.blocks),slots=sum(len(p.slots) for p in self.blocks),payload=sum(len(p.signal) for p in self.blocks),directory=len(_bytes(self,self.blocks)),generation_and_epoch=len(self.generation)+8)
