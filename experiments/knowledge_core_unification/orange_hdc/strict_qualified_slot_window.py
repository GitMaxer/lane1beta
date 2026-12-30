"""Frozen exact detached source slot view, no actual native truth authority."""
import math
from dataclasses import dataclass
from types import MappingProxyType
from qualified_slot_window import QualifiedSlotWindow,SourceRow,QueryPermit,valid_digest
from source_bound_sbc import key_bytes,rank
from native_flat_scope import require
@dataclass(frozen=True,slots=True)
class StrictSlotWindow:
    owner:object;source_pin:str;n:int;bl:int;index:object
    @classmethod
    def build(cls,owner,rows,source_pin,n=16,bl=64):
        w=QualifiedSlotWindow(owner,rows,source_pin,n,bl)
        require(all(math.isfinite(r.salience)and 0<len(r.source_id)<=256 and 0<=r.revision<1<<63 and all(0<len(x)<=256 for x in r.key)for r in rows),'canonical bounded finite source metadata')
        return cls(owner,source_pin,n,bl,MappingProxyType(dict(w.index)))
    def query(self,owner,permit,supplier,snapshot_supplier,row_supplier,codes):
        require(owner is self.owner and type(permit)is QueryPermit and permit.owner is owner and permit.scope is not None and type(permit.revision)is int and 0<=permit.revision<1<<63 and type(permit.source_id)is str and 0<len(permit.source_id)<=256 and valid_digest(permit.source_sha)and valid_digest(permit.fact_sha),'explicit current bounded source permit')
        key_bytes(permit.key);require(all(0<len(x)<=256 for x in permit.key)and supplier()is permit and snapshot_supplier()==self.source_pin,'current exact query and externally validated inventory')
        rows=self.index.get(permit.key,());require(rows,'unknown qualified source slot')
        require(type(codes)is tuple and len(codes)==4 and all(type(c)is tuple and len(c)==self.n and all(type(v)is int and 0<=v<self.bl for v in c)for c in codes),'bounded exact raw query')
        eligible=[];rejected=[];facts_bad=[]
        for r in rows:
            if r.fact_sha!=permit.fact_sha:facts_bad.append(r);continue
            if row_supplier(r)is r:eligible.append(r)
            else:rejected.append(r)
        scored=rank(codes,[dict(episode_id=r.episode_id,codes=r.codes,salience=r.salience)for r in eligible],self.n,self.bl)
        require(supplier()is permit and snapshot_supplier()==self.source_pin and all(row_supplier(r)is r for r in eligible)and all(row_supplier(r)is not r for r in rejected),'exact stable current query/row scope; revival or revoke refuses')
        return dict(hits=scored,eligible=[r.episode_id for r in eligible],stale=[r.episode_id for r in rejected],fact_mismatch=[r.episode_id for r in facts_bad],execution_authority=False,retention_permission=False)
