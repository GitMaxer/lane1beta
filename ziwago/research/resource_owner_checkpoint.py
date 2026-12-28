"""Research-only native isolated synapse split checkpoint with exact resource archive.

The rest of the full native tree is preserved as data-only state. This is not a
general owner serializer, live checkpoint mutation, or replacement of default
runtime. Caller supplies an attested owner scope and expected receipt.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,re
import torch
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from .resource_column_archive import pack,unpack
def sha(x):return hashlib.sha256(x).hexdigest()
def valid_scope(s):return type(s) is str and bool(re.fullmatch(r"[0-9a-f]{64}",s))
@dataclass(frozen=True)
class ResourceOwnerCheckpoint:
    scope:str
    partial:dict
    resource:bytes
    partial_sha256:str
    resource_sha256:str
    full_sha256:str
    receipt_sha256:str

def _contains_identity(v,t):
    if v is t:return True
    if isinstance(v,dict):return any(_contains_identity(x,t) for x in v.values())
    if isinstance(v,list):return any(_contains_identity(x,t) for x in v)
    return False

@torch.no_grad()
def capture(syn,scope):
    if type(syn) is not GenesisSynapse or not valid_scope(scope) or not hasattr(syn,"u_syn") or syn.u_syn.device.type!="cpu" or syn.u_syn.dtype!=torch.float32:
        raise ValueError("isolated native resource owner required")
    full=export_runtime_tree(syn);full_sha=data_sha256(full);attrs=full["attributes"];u=attrs["u_syn"]
    # Preserve native tree object IDs and aliases except resource tensor, which
    # must be a distinct tensor (no hidden alias crossing this split).
    partial=dict(full);partial["attributes"]={k:v for k,v in attrs.items() if k!="u_syn"}
    if _contains_identity(partial,u):raise ValueError("resource aliases another native field")
    blob=pack(u,attrs["mask"],modal=False);p=data_sha256(partial);r=sha(blob)
    if data_sha256(export_runtime_tree(syn))!=full_sha:raise ValueError("native owner changed during capture")
    return ResourceOwnerCheckpoint(scope,partial,blob,p,r,full_sha,data_sha256((scope,p,r,full_sha)))

def reconstruct(checkpoint,scope,expected_sha256):
    z=checkpoint
    if (type(z) is not ResourceOwnerCheckpoint or not valid_scope(scope) or z.scope!=scope or z.receipt_sha256!=expected_sha256
        or data_sha256((z.scope,z.partial_sha256,z.resource_sha256,z.full_sha256))!=expected_sha256
        or data_sha256(z.partial)!=z.partial_sha256 or sha(z.resource)!=z.resource_sha256):
        raise ValueError("resource owner receipt mismatch")
    attrs=z.partial.get("attributes")
    if type(attrs) is not dict or "u_syn" in attrs or not isinstance(attrs.get("mask"),torch.Tensor):raise ValueError("invalid native partial tree")
    u=unpack(z.resource,attrs["mask"],z.resource_sha256);full=dict(z.partial);full["attributes"]=dict(attrs,u_syn=u)
    if data_sha256(full)!=z.full_sha256:raise ValueError("exact native full tree mismatch")
    return full

def restore_into(syn,z,scope,expected_sha256,*,binding=None):
    """Explicitly bound isolated restore. Legacy unbound mutation is refused."""
    from .owner_restore_contract import restore_checkpoint_into
    return restore_checkpoint_into(syn,z,scope,expected_sha256,binding=binding)
