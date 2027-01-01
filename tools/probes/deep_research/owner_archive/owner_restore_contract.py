"""Opt-in single-use restore of a quiescent, exclusively owned CPU GenesisSynapse.

The caller binds the actual receiver object, expected current data head, source
scope, independently trusted artifact digest and selected frame. Fresh staged
state is verified before a single receiver dictionary swap. Old state is kept
unchanged until commit and reattached on post-commit failure. External aliases,
concurrent writers, ABA returning to the same data head and whole-organism
checkpoint/identity semantics are outside this explicit isolated contract.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree,validate_runtime_tree_data
from ziwago.organism.trainer_handoff import data_sha256
from .owner_source_identity import runtime_source_sha256
from .resource_owner_checkpoint import ResourceOwnerCheckpoint,reconstruct,valid_scope
from .tensor_tree_history import TYPES

ROOT_TAG='ziwago.core.synapse:GenesisSynapse';CFG_TAG='ziwago.config:USSynapseCfg'
MAX_OWNER_BYTES=64*1024*1024;MAX_NODES=100_000;MAX_DEPTH=64
STATIC=('cfg','n_pre','n_post','name','externally_clocked','collect_telemetry')


def _budget(value,cap,*,live=False):
    """Bound represented tensors and scalar bytes before cloning a live tree.

    This is no allocator/RSS measurement. Refuse unexportable hidden state or
    shared storage across distinct tensors at the isolated boundary.
    """
    if type(cap) is not int or not 1<=cap<=MAX_OWNER_BYTES:raise ValueError('owner restore byte budget')
    used=0;nodes=0;seen=set();storages={};active=set()
    def visit(v,depth):
        nonlocal used,nodes
        nodes+=1
        if nodes>MAX_NODES or depth>MAX_DEPTH:raise ValueError('owner restore structure budget')
        if isinstance(v,torch.Tensor):
            if id(v) in seen:return
            seen.add(id(v))
            if (v.device.type!='cpu' or str(v.dtype) not in TYPES or v.layout!=torch.strided or v.is_neg() or v.is_conj()
               or v.storage_offset()!=0 or torch._debug_has_internal_overlap(v)!=0):raise ValueError('owner restore tensor layout')
            storage=v.untyped_storage()
            if storage.nbytes():
                k=storage._cdata
                if k in storages:raise ValueError('owner restore distinct shared storage')
                storages[k]=id(v)
            used+=max(v.numel()*v.element_size(),storage.nbytes())
        elif v is None or type(v) is bool:used+=1
        elif type(v) is int:used+=max(1,(v.bit_length()+7)//8)
        elif type(v) is float:used+=8
        elif type(v) in (str,bytes):
            if len(v)>cap-used:raise ValueError('owner restore byte budget')
            used+=len(v.encode() if type(v) is str else v)
        elif type(v) in (dict,list,tuple) or live and type(v) in (GenesisSynapse,USSynapseCfg):
            k=id(v)
            if k in active:raise ValueError('owner restore cyclic/opaque state')
            active.add(k)
            try:
                if type(v) is dict:
                    for key,x in v.items():visit(key,depth+1);visit(x,depth+1)
                elif type(v) in (list,tuple):
                    for x in v:visit(x,depth+1)
                else:visit(vars(v),depth+1)
            finally:active.remove(k)
        else:raise ValueError('owner restore unsupported isolated field')
        if used>cap:raise ValueError('owner restore byte budget')
    visit(value,0);return used


def _root(tree,cap):
    _budget(tree,cap)
    if (type(tree) is not dict or set(tree)!={'__object_id__','__object__','attributes'} or tree['__object__']!=ROOT_TAG
        or type(tree['__object_id__']) is not int or tree['__object_id__']!=1 or type(tree['attributes']) is not dict):raise ValueError('owner restore native root')
    attrs=tree['attributes'];cfg=attrs.get('cfg')
    if (type(cfg) is not dict or set(cfg)!={'__object__','__object_id__','attributes'} or cfg['__object__']!=CFG_TAG
        or type(cfg['__object_id__']) is not int or cfg['__object_id__']==1 or type(cfg['attributes']) is not dict):raise ValueError('owner restore native config')
    # The reviewed isolated owner contains only the native root and config
    # object. The staged graph must not refer to its temporary root or invoke
    # loaders for arbitrary other runtime classes. Future schemas requalify.
    def tags(v):
        if type(v) is dict:
            if '__object_ref__' in v:raise ValueError('owner restore unsupported object reference')
            if '__object__' in v and v is not tree and v is not cfg:raise ValueError('owner restore unexpected class')
            for x in v.values():tags(x)
        elif type(v) in (list,tuple):
            for x in v:tags(x)
    tags(tree)
    if any(type(attrs.get(k)) is not int or attrs[k]<1 for k in ('n_pre','n_post')):raise ValueError('owner restore geometry')
    if any(k not in attrs for k in STATIC):raise ValueError('owner restore missing static contract')
    shape=(attrs['n_post'],attrs['n_pre'])
    for k,dtype in (('mask',torch.bool),('u_syn',torch.float32)):
        t=attrs.get(k)
        if not isinstance(t,torch.Tensor) or t.dtype!=dtype or tuple(t.shape)!=shape:raise ValueError('owner restore resource geometry')
    validate_runtime_tree_data(tree)
    return attrs


def _snapshot(owner,cap):
    if type(owner) is not GenesisSynapse:raise ValueError('explicit isolated native receiver')
    _budget(owner,cap,live=True)
    tree=export_runtime_tree(owner);attrs=_root(tree,cap)
    if set(vars(owner))!=set(attrs):raise ValueError('owner restore hidden receiver fields')
    return tree


def _compatible(prior,source,cap):
    pa=_root(prior,cap);sa=_root(source,cap)
    if any(data_sha256(pa[k])!=data_sha256(sa[k]) for k in STATIC):raise ValueError('owner restore receiver configuration/geometry mismatch')
    # Required live tensor attributes keep geometry/dtype (but not values or
    # topology masks); mutable optional native scalars may be added by ticks.
    for k,a in pa.items():
        if isinstance(a,torch.Tensor):
            b=sa.get(k)
            if not isinstance(b,torch.Tensor) or a.dtype!=b.dtype or a.shape!=b.shape:raise ValueError('owner restore tensor geometry mismatch')


@lru_cache(maxsize=256)
def _short_string_key_digest(key):
    # Pure canonical key order only, never cached tensor/owner/source bytes.
    return data_sha256(key)


def _layout_key_digest(key):
    if type(key) is str and len(key)<=128:return _short_string_key_digest(key)
    return data_sha256(key)


def tensor_layout_sha256(tree):
    """Digest slot alias equivalence and exact logical tensor strides.

    Native data_sha256 binds logical bytes, not strides or alias groups.
    Canonical paths assign stable alias ordinals, not process pointer values.
    """
    slots={};records=[]
    def visit(v,path):
        if isinstance(v,torch.Tensor):
            slot=slots.setdefault(id(v),len(slots))
            records.append((path,slot,str(v.dtype),tuple(v.shape),tuple(v.stride())))
        elif type(v) is dict:
            for k in sorted(v,key=_layout_key_digest):visit(v[k],path+(("key",k),))
        elif type(v) in (list,tuple):
            for i,x in enumerate(v):visit(x,path+(("index",i),))
    visit(tree,());return data_sha256(records)


@dataclass(frozen=True,eq=False)
class ReceiverRestoreBinding:
    receiver:GenesisSynapse
    expected_head_sha256:str
    expected_layout_sha256:str
    runtime_source_sha256:str
    scope:str
    artifact_sha256:str
    frame_index:int|None
    source_layout_sha256:str|None
    max_owner_bytes:int
    _consumed:bool=False
    @property
    def consumed(self):return self._consumed


def bind_owner_restore(receiver,*,expected_head_sha256,scope,artifact_sha256,expected_runtime_source_sha256,frame_index=None,source_layout_sha256=None,max_owner_bytes=MAX_OWNER_BYTES):
    """Explicit one-shot authorization, not portable identity attestation.

    `frame_index=None` binds a direct checkpoint receipt. Otherwise bind the
    separately trusted archive digest and precise frame. Same bytes after an
    unobserved external ABA cannot establish exclusive lifecycle ownership.
    """
    if not all(valid_scope(x) for x in (expected_head_sha256,scope,artifact_sha256,expected_runtime_source_sha256)) or (frame_index is not None and (type(frame_index) is not int or frame_index<0)):
        raise ValueError('owner restore binding receipt')
    # Direct legacy checkpoint receipt binds logical bytes only; require an
    # independent source layout receipt. The portable archive digest already
    # binds encoded layout and alias metadata.
    if (frame_index is None and not valid_scope(source_layout_sha256)) or (source_layout_sha256 is not None and not valid_scope(source_layout_sha256)):
        raise ValueError('owner restore source layout receipt')
    if runtime_source_sha256()!=expected_runtime_source_sha256:raise ValueError('owner restore receiver source version mismatch')
    prior=_snapshot(receiver,max_owner_bytes)
    if data_sha256(prior)!=expected_head_sha256:raise ValueError('owner restore stale receiver head')
    return ReceiverRestoreBinding(receiver,expected_head_sha256,tensor_layout_sha256(prior),expected_runtime_source_sha256,scope,artifact_sha256,frame_index,source_layout_sha256,max_owner_bytes)


def _prior(receiver,binding,scope,artifact_sha256,index):
    if (type(binding) is not ReceiverRestoreBinding or binding.consumed or binding.receiver is not receiver or binding.scope!=scope
        or binding.artifact_sha256!=artifact_sha256 or binding.frame_index!=index):raise ValueError('owner restore wrong receiver or consumed/wrong artifact binding')
    if runtime_source_sha256()!=binding.runtime_source_sha256:raise ValueError('owner restore receiver source version mismatch')
    prior=_snapshot(receiver,binding.max_owner_bytes)
    if data_sha256(prior)!=binding.expected_head_sha256 or tensor_layout_sha256(prior)!=binding.expected_layout_sha256:raise ValueError('owner restore stale receiver head/layout')
    return prior


@torch.no_grad()
def _commit(receiver,binding,prior,full,expected_full_sha256):
    cap=binding.max_owner_bytes
    _compatible(prior,full,cap)
    layout=tensor_layout_sha256(full)
    if data_sha256(full)!=expected_full_sha256 or (binding.source_layout_sha256 is not None and layout!=binding.source_layout_sha256):raise ValueError('owner restore full-state/layout receipt')
    # Stage in a distinct disposable object. No live tensor or config is
    # copied in-place, even if the native loader raises after partial work.
    stage=load_runtime_tree(None,full,_remove_missing_attributes=True)
    staged=_snapshot(stage,cap)
    if stage is receiver or data_sha256(staged)!=expected_full_sha256 or tensor_layout_sha256(staged)!=layout:raise RuntimeError('owner restore staged data/layout mismatch')
    _prior(receiver,binding,binding.scope,binding.artifact_sha256,binding.frame_index)
    old=vars(receiver)
    try:
        object.__setattr__(receiver,'__dict__',vars(stage))
        committed=_snapshot(receiver,cap)
        if data_sha256(committed)!=expected_full_sha256 or tensor_layout_sha256(committed)!=layout:raise RuntimeError('owner restore commit data/layout mismatch')
        object.__setattr__(binding,'_consumed',True)
    except BaseException:
        object.__setattr__(receiver,'__dict__',old)
        object.__setattr__(binding,'_consumed',False)
        rolled=_snapshot(receiver,cap)
        if data_sha256(rolled)!=binding.expected_head_sha256 or tensor_layout_sha256(rolled)!=binding.expected_layout_sha256:raise RuntimeError('owner restore rollback failed')
        raise
    return receiver


def restore_checkpoint_into(receiver,checkpoint,scope,expected_sha256,*,binding):
    prior=_prior(receiver,binding,scope,expected_sha256,None)
    if type(checkpoint) is not ResourceOwnerCheckpoint or type(checkpoint.resource) is not bytes or len(checkpoint.resource)>binding.max_owner_bytes:raise ValueError('owner restore checkpoint budget')
    _budget(checkpoint.partial,binding.max_owner_bytes)
    partial_attrs=checkpoint.partial.get('attributes') if type(checkpoint.partial) is dict else None
    if type(partial_attrs) is not dict or not isinstance(partial_attrs.get('mask'),torch.Tensor) or partial_attrs['mask'].shape!=prior['attributes']['mask'].shape:raise ValueError('owner restore resource geometry')
    full=reconstruct(checkpoint,scope,expected_sha256)
    return _commit(receiver,binding,prior,full,checkpoint.full_sha256)


def restore_archive_into(receiver,blob,index,*,binding):
    from .durable_owner_history import DurableOwnerHistoryReader
    if type(binding) is not ReceiverRestoreBinding or type(index) is not int:raise ValueError('owner restore archive binding')
    prior=_prior(receiver,binding,binding.scope,binding.artifact_sha256,index)
    reader=DurableOwnerHistoryReader(blob,binding.scope,binding.artifact_sha256,max_bytes=binding.max_owner_bytes,max_decoded_bytes=binding.max_owner_bytes)
    full=reader.frame(index)
    return _commit(receiver,binding,prior,full,reader.frames[index]['full_sha256'])


def restore_prepared_archive_into(receiver,prepared,index,*,binding,payload_memo_bytes=0):
    """Reuse a verified immutable index, never reuse receiver or frame state."""
    from .prepared_owner_archive import PreparedOwnerArchive
    if type(binding) is not ReceiverRestoreBinding or type(prepared) is not PreparedOwnerArchive or type(index) is not int:raise ValueError('owner restore prepared archive binding')
    prior=_prior(receiver,binding,prepared.scope,prepared.archive_sha256,index)
    if (prepared.max_bytes>binding.max_owner_bytes or prepared.max_decoded_bytes>binding.max_owner_bytes
        or prepared.raw_index_bytes>binding.max_owner_bytes):raise ValueError('owner restore prepared archive budget mismatch')
    full=prepared.frame(index,payload_memo_bytes=payload_memo_bytes)
    return _commit(receiver,binding,prior,full,prepared.frames[index]['full_sha256'])
