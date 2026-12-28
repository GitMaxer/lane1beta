"""Research-only resource archive timeline bound to original native owner snapshots.

Only resource bytes are compressed; partial full native trees remain separately
held data-only objects, and all their original hashes are required.
"""
from __future__ import annotations
from ziwago.organism.trainer_handoff import data_sha256
from .resource_owner_checkpoint import ResourceOwnerCheckpoint,reconstruct,sha,valid_scope
from .checkpoint_series import CheckpointSeries,CheckpointSeriesReader

class ResourceOwnerTimeline:
    def __init__(self,scope,*,max_depth=3,max_series_bytes=64*1024*1024):
        if not valid_scope(scope):raise ValueError("invalid explicit owner scope")
        self.scope=scope;self.series=CheckpointSeries(max_depth=max_depth,max_series_bytes=max_series_bytes)
        self.records=[];self.partials=[]
    def append(self,z):
        reconstruct(z,self.scope,z.receipt_sha256)
        r=dict(partial_sha256=z.partial_sha256,resource_sha256=z.resource_sha256,full_sha256=z.full_sha256,receipt_sha256=z.receipt_sha256)
        s=self.series.append(z.resource)
        self.records.append(r);self.partials.append(z.partial)
        return s
    def seal(self):
        blob=self.series.pack();m=dict(scope=self.scope,records=self.records.copy(),series_sha256=sha(blob))
        return m,blob,data_sha256(m),tuple(self.partials)

class ResourceOwnerTimelineReader:
    def __init__(self,manifest,blob,partials,scope,expected_manifest_sha):
        if (type(manifest) is not dict or not valid_scope(scope) or manifest.get("scope")!=scope or data_sha256(manifest)!=expected_manifest_sha or
            type(partials) is not tuple or type(manifest.get("records")) is not list or len(partials)!=len(manifest["records"])):
            raise ValueError("owner timeline receipt mismatch")
        self.scope=scope;self.manifest=manifest;self.manifest_sha=expected_manifest_sha;self.partials=partials
        self.reader=CheckpointSeriesReader(blob,manifest["series_sha256"])
        if len(self.reader.entries)!=len(partials):raise ValueError("owner timeline frame count")
    def frame(self,index):
        if data_sha256(self.manifest)!=self.manifest_sha or type(index) is not int or not 0<=index<len(self.partials):raise ValueError("stale owner timeline")
        r=self.manifest["records"][index]
        blob=self.reader.frame(index);partial=self.partials[index]
        z=ResourceOwnerCheckpoint(self.scope,partial,blob,r["partial_sha256"],r["resource_sha256"],r["full_sha256"],r["receipt_sha256"])
        reconstruct(z,self.scope,z.receipt_sha256)
        return z
