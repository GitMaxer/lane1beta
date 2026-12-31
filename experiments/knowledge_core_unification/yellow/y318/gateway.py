"""Detached current-source-qualified exact compressed physical archive gateway."""
from __future__ import annotations
from dataclasses import dataclass
import json
import numpy as np
from ..y286.bridge import qualified
from ..y288.incremental import signatures
from ..y276.bank import canonical,digest
from ..y291.qualified_archive import Archive,ReadPlan
from ..y311.archive import pack,graph
from ..y317.batch import unpack_many

@dataclass(frozen=True,slots=True)
class PhysicalRead:
    raw:np.ndarray
    source_map:np.ndarray
    ach:float
    kind:str
    new_fact_authority:bool=False

class PhysicalArchive(Archive):
    """Reuse exact HKB issuance and source signature lifecycle, store only blobs."""
    def __init__(self,memory,native_owner,encoder,recurrent):
        self._graph=json.loads(canonical(recurrent));*_,self._graph_pin=graph(self._graph)
        super().__init__(memory,native_owner,encoder)
    def _seal(self,entries):
        return digest(canonical([super()._seal(entries),self._graph_pin]))
    def admit(self,key,revision,capture_proof,capture_pins,records,*,expected_root):
        with self._lock:
            self._current();epoch=self._memory.epoch
            if expected_root!=self._root or self._seal(self._entries)!=self._root:raise ValueError('stale or corrupt archive root')
            key=tuple(key);p,pins=qualified(self._memory,key)
            if p!=capture_proof or canonical(pins)!=canonical(capture_pins):raise ValueError('source proof')
            old=self._entries.get(key);expected=0 if old is None else old['revision']+1
            if type(revision) is not int or revision!=expected:raise ValueError('source revision')
            new={}
            for meta,raw,src,ach,physical_pin in records:
                if not isinstance(meta,dict) or not isinstance(physical_pin,str) or not physical_pin:raise ValueError('physical witness')
                if any(canonical(meta.get(k))!=canonical(v) for k,v in dict(owner=self._native,encoder=self._encoder,source=key[5],pins=pins,graph=self._graph_pin).items()):raise ValueError('foreign record scope')
                m=json.loads(canonical(meta));rid=digest(canonical(m))
                if rid in new or m.get('raw')!=digest(np.ascontiguousarray(raw).tobytes()):raise ValueError('duplicate or raw receipt mismatch')
                blob=pack(raw,src,ach,self._graph,m);pin=digest(canonical([p,physical_pin,digest(blob)]))
                new[rid]=dict(meta=m,blob=blob,physical=physical_pin,pin=pin)
            if not new:raise ValueError('empty source')
            sig=signatures(self._memory,(key,))[key]
            entries=self._entries.copy();entries[key]=dict(revision=revision,proof=p,active=True,records=new)
            root=self._seal(entries)
            if not self._memory.current() or self._body._atlas.epoch!=epoch:raise ValueError('source changed')
            self._entries,self._root=entries,root;self._sigs[key]=sig;self._issued=None
            return tuple(new)
    def read(self,requests,plan):
        with self._lock:
            self._current();epoch=self._memory.epoch
            if plan is not self._issued or type(plan) is not ReadPlan or (plan.generation,plan.epoch,plan.root)!=(self._memory.generation,epoch,self._root) or self._seal(self._entries)!=self._root:raise ValueError('stale or foreign plan/root')
            if graph(self._graph)[-1]!=self._graph_pin:raise ValueError('graph changed')
            rq=tuple(requests)
            if not 1<=len(rq)<=65536:raise ValueError('bounded read')
            keys={};order=[]
            for key,record,tick in rq:
                key=tuple(key);e=self._entries.get(key)
                if e is None or not e['active'] or record not in e['records'] or type(tick) not in (int,np.int64,np.int32):raise ValueError('absent/withdrawn source or invalid tick')
                k=(key,record)
                if k not in keys:
                    v=e['records'][record]
                    if digest(canonical(v['meta']))!=record or v['pin']!=digest(canonical([e['proof'],v['physical'],digest(v['blob'])])):raise ValueError('trajectory commitment changed')
                    keys[k]=v
                order.append((k,int(tick)))
            values=unpack_many([v['blob'] for v in keys.values()],self._graph,[v['meta'] for v in keys.values()])
            cache=dict(zip(keys,values,strict=True));out=[]
            for k,t in order:
                a,s,h=cache[k]
                if not 0<=t<len(h):raise ValueError('invalid physical tick')
                x=a[t].copy();q=s[t].copy();x.flags.writeable=False;q.flags.writeable=False
                kind='zonal_observation' if np.any(q>=0) else ('recurrent_only' if np.any(x!=0) else 'raw_silence')
                out.append(PhysicalRead(x,q,float(h[t]),kind))
            if not self._memory.current() or self._body._atlas.epoch!=epoch or self._seal(self._entries)!=self._root:raise ValueError('source changed')
            return tuple(out)
