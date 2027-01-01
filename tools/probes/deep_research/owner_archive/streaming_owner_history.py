"""Experimental transactional streaming isolated owner archive.

Same envelope as durable_owner_history.pack, but caller does not retain prior
full native tensor trees. Explicit exclusive owner identity and scope only;
not a new default runtime or general full-organism checkpoint.
"""
from __future__ import annotations
import copy,zlib
from .durable_owner_history import HEADER,MAGIC,sha,json_bytes,publish_atomic
from .resource_owner_checkpoint import capture,reconstruct,valid_scope
from .checkpoint_series import CheckpointSeries,HEADER as SERIES_HEADER
from .tensor_tree_history import TensorTreeHistory,HEADER as TREE_HEADER
from ziwago.organism.trainer_handoff import data_sha256

class StreamingOwnerHistory:
    def __init__(self,scope,*,split=True,payload_codec_search=False,max_delta_depth=0,max_bytes=64*1024*1024,max_frames=1024,max_meta=8*1024*1024,exact_receipt_each_append=True):
        if not valid_scope(scope) or any(type(q) is not int or q<1 for q in (max_bytes,max_frames,max_meta)):raise ValueError("streaming owner scope/budget")
        self.scope=scope;self.split=bool(split);self.exact_receipt_each_append=bool(exact_receipt_each_append);self.max_bytes=max_bytes;self.max_frames=max_frames;self.max_meta=max_meta;self.rows=[];self._row_json_bytes=0
        self.tensor=TensorTreeHistory(compress_metadata=True,conservative_metadata_budget=not self.exact_receipt_each_append,payload_codec_search=payload_codec_search,max_delta_depth=max_delta_depth,max_bytes=max_bytes,max_frames=max_frames,max_metadata_bytes=max_meta)
        self.resource=CheckpointSeries(max_series_bytes=max_bytes,max_frames=max_frames)
    def _pack(self,tensor,resource,rows):
        if not rows:raise ValueError("empty streaming owner history")
        t=tensor.pack();r=resource.pack() if self.split else b""
        meta=json_bytes(dict(scope=self.scope,mode="split" if self.split else "full",frames=rows,tensor_sha256=sha(t),resource_sha256=sha(r)))
        if len(meta)>self.max_meta:raise ValueError("durable manifest budget")
        z=zlib.compress(meta)
        if HEADER.size+len(z)+len(t)+len(r)>self.max_bytes:raise ValueError("durable archive budget")
        return HEADER.pack(MAGIC,len(z),len(meta),len(t),len(r))+z+t+r
    def _upper_bound(self,tensor,resource,row_json_bytes):
        # Conservative raw metadata length of tree (compressed option can only shrink),
        # exact resource component length, no materialized payload,
        # plus conservative zlib compressBound for manifest with same-length
        # digest placeholders. Actual seal hashes both complete components.
        tlen=TREE_HEADER.size+tensor.metadata_size+tensor.encoded_payload_bytes
        rlen=SERIES_HEADER.size+resource.metadata_size+resource.stored_bytes if self.split else 0
        n=len(json_bytes(dict(scope=self.scope,mode="split" if self.split else "full",frames=[],tensor_sha256="0"*64,resource_sha256="0"*64)))+row_json_bytes
        if n>self.max_meta:raise ValueError("durable manifest budget")
        bound=n+(n>>12)+(n>>14)+(n>>25)+13
        return HEADER.size+tlen+rlen+bound
    def append(self,z):
        if len(self.rows)>=self.max_frames:raise ValueError("streaming owner frame budget")
        full=reconstruct(z,self.scope,z.receipt_sha256)
        # TensorTreeHistory append is copy-on-write. CheckpointSeries append
        # mutates only records/payload list; clone those first. All candidate
        # work and aggregate envelope budget checks happen before commit.
        tensor=copy.copy(self.tensor);resource=copy.copy(self.resource);resource.records=self.resource.records.copy();resource.payload=self.resource.payload.copy()
        row=dict(full_sha256=z.full_sha256)
        if self.split:
            tensor.append(z.partial);resource.append(z.resource)
            row.update(partial_sha256=z.partial_sha256,resource_sha256=z.resource_sha256,receipt_sha256=z.receipt_sha256)
        else:tensor.append(full)
        rows=self.rows+[row]
        row_json_bytes=self._row_json_bytes+len(json_bytes(row))+int(bool(self.rows))
        if self.exact_receipt_each_append:
            encoded=self._pack(tensor,resource,rows);size=len(encoded);digest=sha(encoded);bound=size
        else:
            bound=self._upper_bound(tensor,resource,row_json_bytes);size=None;digest=None
            if bound>self.max_bytes:
                # A conservative bound can exceed a valid compressed archive;
                # use exact check near cap, preserving acceptance equivalence.
                encoded=self._pack(tensor,resource,rows);size=len(encoded);digest=sha(encoded);bound=size
        self.tensor,self.resource,self.rows=tensor,resource,rows
        self._row_json_bytes=row_json_bytes
        return dict(frames=len(rows),serialized_bytes=size,serialized_bytes_upper_bound=bound,archive_sha256=digest,full_sha256=z.full_sha256)
    def pack(self):
        if self._row_json_bytes!=sum(len(json_bytes(r)) for r in self.rows)+max(0,len(self.rows)-1):raise ValueError("streaming manifest accounting")
        return self._pack(self.tensor,self.resource,self.rows)
    def report(self):
        return dict(frames=len(self.rows),unique_tensor_payloads=len(self.tensor.records),tensor_encoded_payload_bytes=sum(map(len,self.tensor.payload.values())),tensor_previous_raw_bytes=sum(len(raw) for _,raw in self.tensor.last_raw),resource_encoded_payload_bytes=self.resource.stored_bytes,resource_previous_raw_bytes=len(self.resource.previous or b""),serialized_bytes=len(self.pack()) if self.rows else 0)

class LiveOwnerArchiveSession:
    """Exclusive caller-owned live source. No automatic native mutation."""
    def __init__(self,owner,run_id,**kw):
        from ziwago.core.synapse import GenesisSynapse
        from ziwago.cortex.moe_cortex import export_runtime_tree
        if type(owner) is not GenesisSynapse or type(run_id) is not str or not run_id:raise ValueError("explicit isolated source owner/run ID")
        self.owner=owner;self.initial_owner_sha256=data_sha256(export_runtime_tree(owner));self.scope=data_sha256((run_id,self.initial_owner_sha256));self.builder=StreamingOwnerHistory(self.scope,**kw)
    def append(self,owner):
        if owner is not self.owner:raise ValueError("foreign live archive owner")
        z=capture(owner,self.scope);return self.builder.append(z)
    def seal(self):
        b=self.builder.pack();return b,self.scope,sha(b)
    def publish(self,path):
        b,scope,digest=self.seal();publish_atomic(path,b,digest,max_bytes=self.builder.max_bytes);return dict(scope=scope,archive_sha256=digest,serialized_bytes=len(b),execution_permitted=False)


def open_owner_archive(owner,run_id,*,split=False,**options):
    """Explicit full-first review entry point; split storage is opt-in.

    This is still isolated, data-only, caller-owned, and does not change the
    standard organism checkpoint path. Preserve legacy research constructors.
    """
    if type(split) is not bool:raise ValueError("explicit archive split mode")
    return LiveOwnerArchiveSession(owner,run_id,split=split,**options)
