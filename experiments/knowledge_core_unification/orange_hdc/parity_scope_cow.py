"""Research-only immutable absolute odd conflict overlay with explicit source/version pins."""
from dataclasses import dataclass
import hashlib,json
import torch
from native_flat_scope import t_sha
@dataclass(frozen=True)
class OddOverlay:
    source:str
    generation:str
    base_sha:str
    target_sha:str
    width:int
    ids:torch.Tensor
    values:torch.Tensor
    payload_sha:str
def make(base,old,width,source,generation):
    if base.shape!=old.shape or base.dtype!=old.dtype or base.dtype!=torch.float64 or not 0<width<base.shape[0] or not source or not generation:raise ValueError('scope shape')
    if not torch.equal(base[width:],old[width:]):raise ValueError('even scope mismatch')
    ids=torch.where((base[:width].view(torch.int64)!=old[:width].view(torch.int64)).any(0))[0]
    values=old[:width,ids].clone().contiguous()
    return OddOverlay(source,generation,t_sha(base),t_sha(old),width,ids.clone(),values,t_sha(ids)+t_sha(values))
def receipt_pin(o):
    return hashlib.sha256(json.dumps(dict(source=o.source,generation=o.generation,base_sha=o.base_sha,target_sha=o.target_sha,width=o.width,payload_sha=o.payload_sha),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def restore(base,o,source,generation,expected_pin):
    if receipt_pin(o)!=expected_pin:raise ValueError('external receipt mismatch')
    if source!=o.source or generation!=o.generation or t_sha(base)!=o.base_sha:raise ValueError('scope or generation mismatch')
    if o.ids.dtype!=torch.int64 or o.values.shape!=(o.width,o.ids.numel()) or o.values.dtype!=base.dtype or not torch.equal(o.ids,torch.unique(o.ids,sorted=True)) or (len(o.ids) and (int(o.ids.min())<0 or int(o.ids.max())>=base.shape[1])):raise ValueError('shape or index')
    if t_sha(o.ids)+t_sha(o.values)!=o.payload_sha:raise ValueError('payload mutation')
    z=base.clone();z[:o.width,o.ids]=o.values
    if t_sha(z)!=o.target_sha:raise ValueError('target digest')
    return z
