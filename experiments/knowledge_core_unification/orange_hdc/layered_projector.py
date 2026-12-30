"""Detached exact absolute native overlays, shared generation guard."""
from dataclasses import dataclass
import hashlib
import torch
from native_flat_scope import require,t_sha
from transition_base_scores import private_scores
def pin(c,v):return hashlib.sha256((t_sha(c)+t_sha(v)).encode()).hexdigest()
def valid(c,v):
    return(c.dtype==torch.int64 and c.ndim==1 and c.device.type=='cpu'and len(c)<=4096 and v.shape==(516,len(c))and v.dtype==torch.float32 and v.device.type=='cpu' and v.is_contiguous() and bool(torch.isfinite(v).all()) and (len(c)==0 or bool(((c>=0)&(c<50257)).all())) and (len(c)<2 or bool((c[1:]>c[:-1]).all())))
def merge(shared_cols,shared_values,private_cols,private_values):
    require(valid(shared_cols,shared_values)and valid(private_cols,private_values),'exact bounded absolute overlays')
    allcols=torch.cat((shared_cols,private_cols)).unique(sorted=True);require(len(allcols)<=4096,'bounded merged native changed columns')
    values=torch.empty((516,len(allcols)),dtype=torch.float32)
    if len(shared_cols):values[:,torch.searchsorted(allcols,shared_cols)]=shared_values
    if len(private_cols):values[:,torch.searchsorted(allcols,private_cols)]=private_values
    require(valid(allcols,values),'canonical merged native absolute columns')
    return allcols,values
@dataclass(frozen=True,eq=False)
class Layer:
    base_sha:str;generation:int;columns:torch.Tensor;values:torch.Tensor;sha:str
    @classmethod
    def build(cls,base_sha,generation,columns,values):
        require(type(base_sha)is str and len(base_sha)==64 and type(generation)is int and generation>=0 and valid(columns,values),'canonical shared absolute layer')
        c=columns.clone();v=values.clone();return cls(base_sha,generation,c,v,pin(c,v))
    def check(self,base_sha):
        require(base_sha==self.base_sha and valid(self.columns,self.values)and pin(self.columns,self.values)==self.sha,'current exact shared overlay')
@dataclass(frozen=True,eq=False)
class Private:
    source_owner:object;source_key:str;source_digest:str;base_sha:str;shared_sha:str;generation:int;columns:torch.Tensor;values:torch.Tensor;sha:str
    @classmethod
    def build(cls,owner,key,source_digest,shared,c,v):
        require(owner is not None and type(key)is str and bool(key)and type(source_digest)is str and len(source_digest)==64 and valid(c,v),'explicit detached private source receipt')
        shared.check(shared.base_sha);c=c.clone();v=v.clone();return cls(owner,key,source_digest,shared.base_sha,shared.sha,shared.generation,c,v,pin(c,v))
    def check(self,owner,key,digest,shared):
        require(owner is self.source_owner and key==self.source_key and digest==self.source_digest and shared.base_sha==self.base_sha and shared.sha==self.shared_sha and shared.generation==self.generation and valid(self.columns,self.values)and pin(self.columns,self.values)==self.sha,'stale/foreign private source or shared generation')
def score(features,base,shared,private,owner,key,source_digest,supplier):
    base_sha=t_sha(base);shared.check(base_sha);require(supplier()is owner,'current external source owner scope')
    private.check(owner,key,source_digest,shared);c,v=merge(shared.columns,shared.values,private.columns,private.values);out=private_scores(features,base,c,v,16)
    require(t_sha(base)==base_sha and supplier()is owner,'exact base and current source scope');shared.check(base_sha);private.check(owner,key,source_digest,shared)
    return out,dict(union_columns=len(c),logical_shared_bytes=shared.columns.numel()*8+shared.values.numel()*4,logical_private_bytes=private.columns.numel()*8+private.values.numel()*4)
