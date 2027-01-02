"""R25 bounded patterns from explicit actual serialized cue inventory only."""
from __future__ import annotations
from dataclasses import dataclass
import time,math,hashlib
import numpy as np
from .joint_signed_group import JointSignedSlabSession,patterns_for,pattern_metadata_bytes,JOINT_BLOCK_GROUP_BYTES,PATTERN_VALUE_BYTES
from .slab_anchor_envelope import SlabAnchorSession
from .repeated_interaction import _ids,ANCHOR_METADATA_BYTES

@dataclass(frozen=True,eq=False)
class InventoryBatch:
    joint:object
    inventory_cap:int
    inventory_actual_requests:int
    inventory_valid_requests:int
    inventory_empty_requests:int
    inventory_invalid_requests:int
    inventory_distinct_patterns:int
    inventory_selected_patterns:int
    inventory_omitted_occurrences:int
    inventory_budget_limited_patterns:int
    inventory_preflight_query_bytes:int
    inventory_preflight_stock_interactions:int
    inventory_preflight_cpu_ms:float
    inventory_pattern_sha:str
    def __getattr__(self,name):return getattr(self.joint,name)

class RequestInventorySession(JointSignedSlabSession):
    """Actual request-list plan; no source payload, no prospective score."""
    def __init__(self,bank,*,max_anchor_bytes,group_size=64,max_patterns=8):
        super().__init__(bank,max_anchor_bytes=max_anchor_bytes,group_size=group_size,patterns='full')
        if type(max_patterns)is not int or max_patterns not in (2,8):raise ValueError('explicit inventory cap 2 or8')
        self.inventory_cap=max_patterns
    def _pattern_keys(self,active):
        if not hasattr(self,'_planned_patterns'):raise RuntimeError('explicit source-current request inventory absent')
        return self._planned_patterns
    def _pattern_extra(self,keys,ngroups):
        used={i for k in keys for i in k[0]}
        return ngroups*(len(keys)*PATTERN_VALUE_BYTES+len(used)*JOINT_BLOCK_GROUP_BYTES)+sum(pattern_metadata_bytes(k)for k in keys)
    def _plan_batch_extra(self,contexts,offsets):
        if not hasattr(self,'_inventory_metrics'):raise RuntimeError('explicit inventory serialization required')
        start=time.process_time_ns();m=self._inventory_metrics;first=contexts[0];ids,_=_ids(first.active)
        self._planned_patterns=()
        m['actual_requests']=len(contexts)-1
        n=sum(e-a for _,a,e in offsets);ng=sum((e-a+self.group_size-1)//self.group_size for _,a,e in offsets)
        slices=self.bank.layout.slices
        original=sum(n*16+(slices[i].stop-slices[i].start)*4+ANCHOR_METADATA_BYTES for i in ids)if n else 0
        original+=SlabAnchorSession._extra_anchor_bytes(self,offsets,ids)
        if original>self.max_anchor_bytes:raise MemoryError('explicit base anchor/slab cap exceeded before source scan')
        if not n or len(contexts)<=1:
            m['empty_requests']=len(contexts)-1;m['cpu']=(time.process_time_ns()-start)/1e6;return
        q0,ids0,_,calls=self._queries(first,True);m['interactions']+=calls
        norms={i:float(np.linalg.norm(v))for i,v in q0.items()};a64={i:v.astype(np.float64)for i,v in q0.items()}
        m['bytes']+=sum(2*v.nbytes+a64[i].nbytes for i,v in q0.items())
        chosen=[];seen=set();budget_limited=set();selected_zones={z for z,_,_ in offsets}
        for ctx in contexts[1:]:
            if not selected_zones.intersection(ctx.selection):m['empty_requests']+=1;continue
            q,ids,_,calls=self._queries(ctx,True);m['interactions']+=calls
            signs=[];valid=True
            for i in sorted(ids):
                v=q[i];nq=float(np.linalg.norm(v));na=norms[i];x=v.astype(np.float64)
                # Stock norm and FP64 sign only; no source rows/cosines.
                m['bytes']+=2*v.nbytes+2*x.nbytes+a64[i].nbytes
                if min(nq,na)<1e-12 or not math.isfinite(nq)or not math.isfinite(na)or nq/na>1e6:
                    valid=False
                signs.append(1 if float(np.dot(a64[i],x))>=0 else -1)
            if not valid:m['invalid_requests']+=1;continue
            key=(tuple(sorted(ids)),tuple(signs))
            if not set(key[0])<=set(ids0):raise RuntimeError('actual pattern outside prevalidated source mask')
            m['valid_requests']+=1;m['bytes']+=pattern_metadata_bytes(key)
            seen.add(key)
            if key in chosen:continue
            if len(chosen)<self.inventory_cap:
                cand=tuple(chosen)+(key,)
                if original+self._pattern_extra(cand,ng)<=self.max_anchor_bytes:
                    chosen.append(key);continue
                budget_limited.add(key)
            m['omitted_occurrences']+=1
        self._planned_patterns=tuple(chosen)
        encoded=b''.join(bytes((len(ids),*ids,*(int(s>0)for s in signs)))for ids,signs in chosen)
        m['bytes']+=len(encoded);m['pattern_sha']=hashlib.sha256(encoded).hexdigest()
        m['distinct']=len(seen);m['selected']=len(chosen);m['budget_limited']=len(budget_limited)
        m['cpu']=(time.process_time_ns()-start)/1e6
    def read_sequence(self,requests,*,grouped_qualification=False):
        if hasattr(self,'_inventory_metrics'):raise RuntimeError('caller serialization required')
        m=dict(actual_requests=0,valid_requests=0,empty_requests=0,invalid_requests=0,distinct=0,selected=0,omitted_occurrences=0,budget_limited=0,bytes=0,interactions=0,cpu=0.,pattern_sha=hashlib.sha256(b'').hexdigest())
        self._inventory_metrics=m
        try:b=super().read_sequence(requests,grouped_qualification=grouped_qualification)
        finally:
            del self._inventory_metrics
            if hasattr(self,'_planned_patterns'):del self._planned_patterns
        return InventoryBatch(b,self.inventory_cap,m['actual_requests'],m['valid_requests'],m['empty_requests'],m['invalid_requests'],
             m['distinct'],m['selected'],m['omitted_occurrences'],m['budget_limited'],m['bytes'],m['interactions'],m['cpu'],m['pattern_sha'])
