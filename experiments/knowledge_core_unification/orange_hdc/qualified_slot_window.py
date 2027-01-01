"""Detached exact observed-source directory; external native authority separate."""
from dataclasses import dataclass
from types import MappingProxyType
from source_bound_sbc import rank,key_bytes
from native_flat_scope import require
import re,hashlib,json
HEX=re.compile(r'[a-f0-9]{64}\Z')
@dataclass(frozen=True,eq=False)
class QueryPermit:
 owner:object;scope:object;key:tuple;source_id:str;revision:int;source_sha:str;fact_sha:str
@dataclass(frozen=True,eq=False)
class SourceRow:
 episode_id:int;key:tuple;codes:tuple;salience:float;source_id:str;revision:int;source_sha:str;fact_sha:str;row_sha:str
def valid_digest(x):return type(x)is str and HEX.fullmatch(x) is not None
class QualifiedSlotWindow:
 def __init__(self,owner,rows,source_pin,n=16,bl=64):
    require(owner is not None and type(rows)is tuple and 0<len(rows)<=9600 and valid_digest(source_pin),'exact bounded historical owner inventory')
    self.owner=owner;self.source_pin=source_pin;self.n=n;self.bl=bl;index={};seen=set()
    for r in rows:
        require(type(r)is SourceRow and type(r.episode_id)is int and r.episode_id>=0 and r.episode_id not in seen and type(r.revision)is int and r.revision>=0 and type(r.source_id)is str and all(valid_digest(v)for v in(r.source_sha,r.fact_sha,r.row_sha)),'canonical explicit source row metadata')
        key_bytes(r.key);require(type(r.codes)is tuple and len(r.codes)==4 and all(type(c)is tuple and len(c)==n and all(type(v)is int and 0<=v<bl for v in c)for c in r.codes)and type(r.salience)is float,'canonical exact raw row geometry')
        seen.add(r.episode_id);index.setdefault(r.key,[]).append(r)
    self.index=MappingProxyType({k:tuple(v)for k,v in index.items()})
 def query(self,owner,permit,supplier,snapshot_supplier,row_supplier,codes):
    require(owner is self.owner and type(permit)is QueryPermit and permit.owner is owner and permit.scope is not None and type(permit.revision)is int and permit.revision>=0 and type(permit.source_id)is str and valid_digest(permit.source_sha)and valid_digest(permit.fact_sha),'explicit current owner/source permit')
    key_bytes(permit.key);require(supplier()is permit and snapshot_supplier()==self.source_pin,'current exact source and externally validated inventory')
    rows=self.index.get(permit.key,());require(rows,'unknown qualified source slot')
    require(type(codes)is tuple and len(codes)==4 and all(type(c)is tuple and len(c)==self.n and all(type(v)is int and 0<=v<self.bl for v in c)for c in codes),'bounded native raw query geometry')
    eligible=[];rejected=[]
    for r in rows:
        if row_supplier(r)is r:eligible.append(r)
        else:rejected.append(r.episode_id)
    hits=rank(codes,[dict(episode_id=r.episode_id,codes=r.codes,salience=r.salience)for r in eligible],self.n,self.bl)
    require(supplier()is permit and snapshot_supplier()==self.source_pin and all(row_supplier(r)is r for r in eligible),'stale current query or eligible source row after scoring')
    return dict(hits=hits,rejected=rejected,eligible=[r.episode_id for r in eligible],execution_authority=False,retention_permission=False)
