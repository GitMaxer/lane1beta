"""Source-attested, bounded fast/deep memory; detached experiment.

External immutable receipt ledger is the sole factual authority. The model
does not authenticate real-world group identities; production adapter must.
"""
from dataclasses import dataclass,field
from types import MappingProxyType
from hashlib import sha256
import json
from itertools import product
from .codec import candidates, Codec
from ..purple_tt_consolidation_20270101.carrier import field_valid,equivalent

def digest(value):
    return sha256(json.dumps(value,separators=(",",":"),allow_nan=False).encode()).hexdigest()

# Compact source fingerprint: a single digest of three half-tolerance
# cells plus exact ordinal. During verification check the 27 neighboring
# triples in bounded order, current cell first. A matching cell or
# neighbor bounds each coordinate difference by <1e-8 (floating rounding
# caveat). This is a trusted external witness, not authentication.
CELL=5e-9

def _cells(value):
    return tuple(round(x/CELL) for x in value[:3])

def _signature(pin,cells,ordinal):
    return sha256(pin.encode()+repr((*cells,ordinal)).encode()).digest()[:16]

def value_signature(pin,value):
    return _signature(pin,_cells(value),round(value[3]*63))

def signature_matches(pin,value,reference):
    cells=_cells(value);ordinal=round(value[3]*63)
    for offsets in product((0,-1,1),repeat=3):
        if _signature(pin,tuple(k+d for k,d in zip(cells,offsets,strict=True)),ordinal)==reference:
            return True
    return False

@dataclass(frozen=True)
class Receipt:
    namespace:str
    key:tuple
    group:str
    revision:int
    value:tuple|None
    @property
    def pin(self):
        return digest((self.namespace,self.key,self.group,self.revision,self.value))

@dataclass(frozen=True)
class Ledger:
    namespace:str
    epoch:int
    parent:str
    receipts:tuple
    _head:str = field(init=False,repr=False,compare=False)
    _resolved:object = field(init=False,repr=False,compare=False)
    _pin_view:object = field(init=False,repr=False,compare=False)
    def __post_init__(self):
        # A separate, immutable source index. Recomputed whenever a new
        # Ledger instance is constructed, including dataclasses.replace.
        if any(r.namespace!=self.namespace for r in self.receipts):
            raise ValueError("foreign receipt")
        if len({(r.key,r.group) for r in self.receipts})!=len(self.receipts):
            raise ValueError("duplicate receipt identity")
        object.__setattr__(self,"_head",digest((self.namespace,self.epoch,self.parent,tuple(r.pin for r in self.receipts))))
        resolved=self._resolve()
        object.__setattr__(self,"_resolved",MappingProxyType(resolved))
        object.__setattr__(self,"_pin_view",MappingProxyType({k:(s,p,value_signature(p,v) if s=="observed" else None)
                                                                  for k,(s,p,v) in resolved.items()}))
    @classmethod
    def create(cls,namespace):
        return cls(namespace,0,"",())
    @property
    def head(self):
        return self._head
    def observe(self,changes):
        rows={(r.key,r.group):r for r in self.receipts}
        seen=set()
        for key,group,revision,value in changes:
            if not group or type(revision) is not int or revision<0 or (key,group) in seen:
                raise ValueError("receipt identity")
            seen.add((key,group))
            prior=rows.get((key,group))
            if revision != (prior.revision+1 if prior else 0):
                raise ValueError("revision")
            if value is not None and not field_valid(value):
                raise ValueError("receipt value")
            rows[key,group]=Receipt(self.namespace,key,group,revision,
                                  None if value is None else tuple(map(float,value)))
        return Ledger(self.namespace,self.epoch+1,self.head,tuple(sorted(rows.values(),key=lambda r:(r.key,r.group))))
    def resolved(self):
        return self._resolved
    def pin_view(self):
        return self._pin_view
    def _resolve(self):
        by={}
        for r in self.receipts:by.setdefault(r.key,[]).append(r)
        out={}
        for key,rows in by.items():
            current=[r for r in rows if r.value is not None]
            if not current:
                out[key]=("revoked",None,None)
            elif len(current)<2 or any(r.value!=current[0].value for r in current):
                out[key]=("uncertain",None,None)
            else:
                out[key]=("observed",digest(tuple(r.pin for r in current)),current[0].value)
        return out

def tile_digest(shape,pins,codec,overlay):
    h=sha256(json.dumps([shape,pins,codec.kind,overlay],separators=(",",":"),allow_nan=False).encode())
    for a in codec.arrays:
        h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()

@dataclass(frozen=True)
class Tile:
    shape:tuple
    pins:tuple
    codec:Codec
    overlay:tuple
    seal:str
    @classmethod
    def make(cls,shape,records,payload_cap,*,strategy,cp_steps=120):
        records=dict(records)
        variants=candidates(shape,{k:v for k,(p,v) in records.items()},payload_cap,cp_steps=cp_steps,
                            methods=("flat","tt","cp") if strategy in ("adaptive","bounded") else ("flat",strategy),
                            cp_prune=strategy=="bounded")
        if strategy=="flat": chosen=variants["flat"]
        elif strategy in ("tt","cp"):
            chosen=variants[strategy] or variants["flat"]
        else:
            chosen=min((x for x in variants.values() if x is not None),key=lambda c:c.nbytes,default=None)
        if not chosen:raise ValueError("payload capacity")
        pins=tuple(sorted((k,p) for k,(p,v) in records.items()))
        return cls(shape,pins,chosen,(),tile_digest(shape,pins,chosen,()))
    def valid(self):
        try:return self.seal==tile_digest(self.shape,self.pins,self.codec,self.overlay)
        except (ValueError,TypeError,AttributeError,OverflowError):return False
    def live(self):
        out=dict(self.pins)
        for k,p,v in self.overlay:
            if v is None:out.pop(k,None)
            else:out[k]=p
        return out
    def read(self,key,pin,indices=None,overlay=None):
        if indices is None:indices={k:(p,i) for i,(k,p) in enumerate(self.pins)}
        if overlay is None:overlay={k:(p,v) for k,p,v in self.overlay}
        if key in overlay:
            p,v=overlay[key]
            if v is None:return "not_present",None
        elif key in indices:
            p,i=indices[key];v=self.codec.read(key,i)
        else:return "not_present",None
        if pin!=p:return "stale_pin",None
        if not field_valid(v):return "interference",None
        return "observed",tuple(v)
    def apply(self,target,overlay_cap,payload_cap,strategy,cp_steps):
        if not self.valid():raise ValueError("corrupt tile")
        live=self.live(); overrides={k:(p,v) for k,p,v in self.overlay}
        for key in sorted(live.keys()|target.keys()):
            p=target.get(key,(None,None))[0]
            if p==live.get(key):continue
            overrides[key]=target.get(key,(None,None))
        if len(overrides)>overlay_cap:
            # Compaction from the current authoritative target; no change to unrelated tiles.
            return Tile.make(self.shape,target,payload_cap,strategy=strategy,cp_steps=cp_steps),True
        data=tuple(sorted((k,p,v) for k,(p,v) in overrides.items()))
        if data==self.overlay:return self,False
        return Tile(self.shape,self.pins,self.codec,data,tile_digest(self.shape,self.pins,self.codec,data)),False
    def sizes(self):
        return {"deep":self.codec.nbytes,"directory":len(json.dumps(self.pins,separators=(",",":")).encode()),
                "overlay":len(json.dumps(self.overlay,separators=(",",":")).encode()),"seal":64}

def memory_digest(namespace,head,epoch,shape,limit,overlay_cap,tile_cap,strategy,tiles,rejected):
    return digest((namespace,head,epoch,shape,limit,overlay_cap,tile_cap,strategy,tuple((i,t.seal) for i,t in tiles),rejected))

@dataclass(frozen=True)
class Memory:
    namespace:str
    source_head:str
    epoch:int
    shape:tuple
    record_cap:int
    overlay_cap:int
    tile_cap:int
    strategy:str
    tiles:tuple
    rejected:int
    seal:str
    @classmethod
    def build(cls,ledger,shape,record_cap=120,overlay_cap=4,tile_cap=16,strategy="adaptive",cp_steps=120):
        if strategy not in ("adaptive","bounded","flat","cp","tt") or record_cap<1 or overlay_cap<0 or tile_cap<1:
            raise ValueError("configuration")
        bootstrap=cls(ledger.namespace,ledger.parent,-1,shape,record_cap,overlay_cap,tile_cap,strategy,(),0,"")
        return bootstrap._reconcile(ledger,cp_steps,bootstrap=True)[0]
    def valid(self):
        try:
            return self.seal==memory_digest(self.namespace,self.source_head,self.epoch,self.shape,self.record_cap,
                                             self.overlay_cap,self.tile_cap,self.strategy,self.tiles,self.rejected) and all(t.valid() for _,t in self.tiles)
        except (ValueError,TypeError,AttributeError,OverflowError):return False
    def refresh(self,ledger,cp_steps=120):
        if not self.valid():raise ValueError("corrupt memory")
        if self.namespace!=ledger.namespace or ledger.epoch!=self.epoch+1 or ledger.parent!=self.source_head:
            raise ValueError("foreign, stale or skipped generation")
        return self._reconcile(ledger,cp_steps)
    def _reconcile(self,ledger,cp_steps,bootstrap=False):
        target={}
        for k,(s,p,v) in ledger.resolved().items():
            if len(k)!=len(self.shape) or any(type(i) is not int or i<0 for i in k) or any(i>=n for i,n in zip(k[1:],self.shape[:-1],strict=True)):
                raise ValueError("typed key bounds")
            if s=="observed":target.setdefault(k[0],{})[k[1:]]=(p,v)
        old=dict(self.tiles); result={}; rejected=0; compacted=[]
        # Empty retired tiles no longer consume capacity. Old active tiles
        # are protected from admission pressure by newly discovered domains.
        priority=sorted(old.keys()&target.keys())+sorted(target.keys()-old.keys())
        for tile_id in priority[self.tile_cap:]:
            rejected+=len(target[tile_id])
        for tile_id in priority[:self.tile_cap]:
            available=target[tile_id]
            tile=old.get(tile_id)
            # Old still-present addresses are protected before admission of newly acquired facts.
            prior=set(tile.live()) if tile else set()
            keep=sorted(prior&available.keys())+sorted(available.keys()-prior)
            chosen={k:available[k] for k in keep[:self.record_cap]}
            rejected+=len(keep[self.record_cap:])
            if tile is None:
                if chosen:result[tile_id]=Tile.make(self.shape,chosen,self.record_cap*32,strategy=self.strategy,cp_steps=cp_steps)
            else:
                updated,compacted_now=tile.apply(chosen,self.overlay_cap,self.record_cap*32,self.strategy,cp_steps)
                result[tile_id]=updated
                if compacted_now:compacted.append(tile_id)
        tiles=tuple(sorted(result.items()))
        seal=memory_digest(self.namespace,ledger.head,ledger.epoch,self.shape,self.record_cap,
                           self.overlay_cap,self.tile_cap,self.strategy,tiles,rejected)
        return Memory(self.namespace,ledger.head,ledger.epoch,self.shape,self.record_cap,
                      self.overlay_cap,self.tile_cap,self.strategy,tiles,rejected,seal),tuple(compacted)
    def read_many(self,keys,ledger):
        keys=tuple(keys)
        if ledger.namespace!=self.namespace or ledger.head!=self.source_head or ledger.epoch!=self.epoch:
            return tuple(("stale",None) for _ in keys)
        if not self.valid():
            return tuple(("interference",None) for _ in keys)
        source=ledger.pin_view()
        tiles=dict(self.tiles)
        directory={n:{k:(p,i) for i,(k,p) in enumerate(t.pins)} for n,t in self.tiles}
        overlay={n:{k:(p,v) for k,p,v in t.overlay} for n,t in self.tiles}
        out=[]
        for k in keys:
            status,p,signature=source.get(k,("unknown",None,None))
            if status!="observed":out.append((status,None));continue
            t=tiles.get(k[0])
            status,value=t.read(k[1:],p,directory[k[0]],overlay[k[0]]) if t else ("missing",None)
            if status in ("missing","not_present") and self.rejected:
                out.append(("capacity",None))
            elif status=="observed" and not signature_matches(p,value,signature):
                out.append(("source_content_mismatch",None))
            else:
                out.append((status,value))
        return tuple(out)
