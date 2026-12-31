"""Current HKB witness-bound historical dual-lane receipts; no new fact authority."""
from __future__ import annotations
from dataclasses import dataclass
from threading import RLock
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y288.incremental import signatures,requalify
from ..y276.bank import canonical,digest
from ..y290.codec import pack,unpack

@dataclass(frozen=True,slots=True)
class ReadPlan:
    generation:str
    epoch:int
    root:str

@dataclass(frozen=True,slots=True)
class PhysicalRead:
    """Raw recurrence is a historical physical observation, not a new factual witness."""
    raw:np.ndarray
    gated:np.ndarray
    winners:int
    kind:str
    new_fact_authority:bool=False

class Archive:
    def __init__(self,memory,native_owner,encoder):
        if type(memory) is not Memory or not memory.current() or not memory.content_current():raise ValueError('HKB generation')
        if not isinstance(native_owner,str) or not native_owner or not isinstance(encoder,str) or not encoder:raise ValueError('physical scope')
        self._memory=memory;self._body=memory.owner;self._native=native_owner;self._encoder=encoder
        self._lock=RLock();self._entries={};self._sigs={};self._issued=None
        self._root=self._seal({})
    def _seal(self,entries):
        return digest(canonical(dict(owner=self._native,encoder=self._encoder,sources={digest(canonical(k)):dict(revision=e['revision'],proof=e['proof'],active=e['active'],records={r:row['pin'] for r,row in e['records'].items()}) for k,e in entries.items()})))
    @property
    def root(self):return self._root
    def _current(self):
        if not self._memory.current() or not self._memory.content_current():raise ValueError('refresh current HKB')
    def admit(self,key,revision,capture_proof,capture_pins,records,*,expected_root):
        """Whole source revision. Receipt bytes must independently originate from audited capture."""
        with self._lock:
            self._current();epoch=self._memory.epoch
            if expected_root!=self._root:raise ValueError('stale archive root')
            key=tuple(key);p,pins=qualified(self._memory,key)
            if p!=capture_proof or canonical(pins)!=canonical(capture_pins):raise ValueError('source proof')
            old=self._entries.get(key);expected=0 if old is None else old['revision']+1
            if type(revision) is not int or revision!=expected:raise ValueError('source revision')
            new={}
            for meta,raw,gated,winners,physical_pin in records:
                if not isinstance(meta,dict) or not isinstance(physical_pin,str) or not physical_pin:raise ValueError('physical pin')
                if any(canonical(meta.get(k))!=canonical(v) for k,v in dict(owner=self._native,encoder=self._encoder,source=key[5],pins=pins).items()):raise ValueError('foreign record scope')
                # immutable metadata copy, archive pin binds witness plus exact dual-lane bytes.
                import json
                m=json.loads(canonical(meta));rid=digest(canonical(m))
                if rid in new:raise ValueError('duplicate trajectory')
                blob=pack(raw,gated,winners,m);pin=digest(canonical([p,physical_pin,digest(blob)]))
                new[rid]=dict(meta=m,blob=blob,pin=pin)
            if not new:raise ValueError('empty source')
            sig=signatures(self._memory,(key,))[key]
            entries=self._entries.copy();entries[key]=dict(revision=revision,proof=p,active=True,records=new)
            root=self._seal(entries)
            if not self._memory.current() or self._body._atlas.epoch!=epoch:raise ValueError('source changed')
            self._entries,self._root=entries,root;self._sigs[key]=sig;self._issued=None
            return tuple(new)
    def issue(self):
        with self._lock:
            self._current();self._issued=ReadPlan(self._memory.generation,self._memory.epoch,self._root);return self._issued
    def read(self,requests,plan):
        """Group tick queries by trajectory; one decompression; atomic refusal on any stale request."""
        with self._lock:
            self._current();epoch=self._memory.epoch
            if plan is not self._issued or type(plan) is not ReadPlan or (plan.generation,plan.epoch,plan.root)!=(self._memory.generation,epoch,self._root):raise ValueError('stale or foreign plan')
            cache={};out=[]
            for key,record,tick in requests:
                key=tuple(key);e=self._entries.get(key)
                if e is None or not e['active'] or record not in e['records']:raise ValueError('absent or withdrawn source')
                k=(key,record)
                if k not in cache:
                    v=e['records'][record];cache[k]=unpack(v['blob'],v['meta'])
                a,b,w=cache[k]
                if not isinstance(tick,(int,np.integer)) or not 0<=tick<len(w):raise ValueError('physical tick')
                x=a[tick].copy();y=b[tick].copy();n=int(w[tick])
                kind='zonal_observation' if n else ('recurrent_only' if np.any(x!=0) else 'raw_silence')
                x.flags.writeable=False;y.flags.writeable=False
                out.append(PhysicalRead(x,y,n,kind))
            if not self._memory.current() or self._body._atlas.epoch!=epoch:raise ValueError('source changed')
            return tuple(out)
    def refresh(self,memory):
        """Current-generation source signature refresh; only affected receipts become inaccessible."""
        with self._lock:
            old=self._memory
            if type(memory) is not Memory or memory.owner is not self._body or (memory.width,memory.seed,memory.predicates)!=(old.width,old.seed,old.predicates) or not memory.current() or not memory.content_current() or not old.content_current():raise ValueError('current same-layout intact HKB')
            if memory.epoch==old.epoch and memory.generation==old.generation:return dict(revoked=0,preserved=sum(e['active'] for e in self._entries.values()),rechecked=0)
            epoch=memory.epoch;keys=tuple(sorted(k for k,e in self._entries.items() if e['active']))
            sigs=signatures(memory,keys);changed=tuple(k for k in keys if sigs[k]!=self._sigs[k]);verified,_=requalify(memory,changed)
            entries=self._entries.copy();bad=[]
            for k in changed:
                if verified[k]!=entries[k]['proof']:
                    bad.append(k);entries[k]={**entries[k],'active':False,'records':{}}
            root=self._seal(entries)
            if not memory.current() or self._body._atlas.epoch!=epoch:raise ValueError('concurrent source update')
            self._memory,self._entries,self._root=memory,entries,root;self._sigs={k:sigs[k] for k in keys if k not in bad};self._issued=None
            return dict(revoked=len(bad),preserved=len(keys)-len(bad),rechecked=len(changed))
