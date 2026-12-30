"""Detached prospective witness-scoped row metadata reference.

No checkpoint file parsing, loader, restore, native owner or executable payload.
Only in-memory typed descriptors and exact commitments to externally trusted
native bank/trace/source anchors. Source authority stays in the original Registry.
"""
import hashlib, struct
from dataclasses import dataclass
import numpy as np

def require(v, msg):
    if not v: raise ValueError(msg)

def digest(data):
    return hashlib.sha256(data).digest()

def sha32(x):
    require(type(x) is bytes and len(x)==32, "exact SHA-256 pin")
    return x

def frame(b):
    require(type(b) is bytes and len(b)<2**32, "bounded bytes")
    return struct.pack("<I",len(b))+b

def utf8(s):
    return frame(s.encode("utf-8","strict"))

def row_name(namespace, slot):
    return digest(b"lane1.witness.row-id.v1\0"+sha32(namespace)+struct.pack("<H",slot))

def query_bytes(q):
    require(type(q) is np.ndarray and q.dtype==np.dtype("<f4")
            and q.shape==(64,) and np.isfinite(q).all(), "exact native pole geometry")
    return np.ascontiguousarray(q).tobytes()

def receipt_commitment(r):
    h=hashlib.sha256(b"lane1.witness.occurrence.v1\0")
    for field in (r.scope,r.source_id,r.occurrence_id,r.role,r.source_class,r.identity):
        h.update(utf8(field))
    h.update(struct.pack("<III",r.revision,r.start,r.end))
    h.update(frame(r.raw))
    return h.digest()

def registry_commitment(registry):
    # This is an attestation of the native PilotScope Registry, not a second
    # authority, file format or parser. Its append order defines stable ordinals.
    h=hashlib.sha256(b"lane1.witness.registry.v1\0")
    h.update(struct.pack("<IQI",registry.cap,registry.epoch,len(registry._occ)))
    for occurrence_id,r in registry._occ.items():
        require(occurrence_id==r.occurrence_id, "occurrence mismatch")
        for field in (r.scope,r.source_id,r.occurrence_id,r.role,r.source_class,r.identity):
            h.update(utf8(field))
        h.update(struct.pack("<III?",r.revision,r.start,r.end,occurrence_id in registry._revoked))
        h.update(frame(r.raw))
    h.update(struct.pack("<I",len(registry._source)))
    for (scope,sid),(rev,raw_sha) in sorted(registry._source.items()):
        h.update(utf8(scope)+utf8(sid)+struct.pack("<I",rev)+sha32(bytes.fromhex(raw_sha)))
    return h.digest()

@dataclass(frozen=True)
class Anchor:
    lineage: bytes
    runtime: bytes
    writer: bytes
    reader: bytes
    tokenizer: bytes
    bank: bytes
    trace: bytes
    # This is external trusted evidence, not proof merely because it was in a file.
    def __post_init__(self):
        for v in vars(self).values(): sha32(v)

@dataclass(frozen=True)
class RowDescriptor:
    slot: int
    occurrence_ordinal: int
    receipt_sha: bytes
    pole_sha: bytes
    def __post_init__(self):
        require(type(self.slot) is int and 0<=self.slot<4096
                and type(self.occurrence_ordinal) is int and 0<=self.occurrence_ordinal<65536,
                "bounded physical row/occurrence ordinal")
        sha32(self.receipt_sha)
        sha32(self.pole_sha)
    def commitment_bytes(self):
        return struct.pack("<HH",self.slot,self.occurrence_ordinal)+self.receipt_sha+self.pole_sha

@dataclass(frozen=True)
class Manifest:
    anchor: Anchor
    registry_epoch: int
    registry_sha: bytes
    capacity: int
    rows: tuple
    def __post_init__(self):
        require(type(self.anchor) is Anchor and type(self.registry_epoch) is int
                and 0<=self.registry_epoch<2**64 and type(self.capacity) is int
                and 1<=self.capacity<=4096 and type(self.rows) is tuple
                and len(self.rows)<=self.capacity and all(type(r) is RowDescriptor and r.slot==i
                for i,r in enumerate(self.rows)), "ordered typed manifest")
        sha32(self.registry_sha)
    def commitment_bytes(self):
        # Canonical attestation bytes only; there is deliberately no decoder.
        return (b"LANE1-WITNESS-ROW-V1\0"+b"".join(vars(self.anchor).values())
                +struct.pack("<QHH",self.registry_epoch,self.capacity,len(self.rows))
                +self.registry_sha+b"".join(r.commitment_bytes() for r in self.rows))
    @property
    def sha(self): return digest(self.commitment_bytes())

def make_manifest(anchor,registry,rows,poles,capacity=4096):
    require(type(anchor) is Anchor and type(rows) is tuple and len(rows)<=capacity
            and type(poles) is np.ndarray and poles.shape==(len(rows),64)
            and poles.dtype==np.dtype("<f4"),"bounded native row inventory")
    # Only authoritative append-order ordinals; never sort or compact them.
    occurrences=tuple(registry._occ.values())
    require(len(occurrences)<=65536,"source budget")
    ordinal={r.occurrence_id:i for i,r in enumerate(occurrences)}
    records=[]
    for i,r in enumerate(rows):
        j=ordinal.get(r.receipt.occurrence_id)
        require(j is not None and type(occurrences[j]) is type(r.receipt) and occurrences[j]==r.receipt,"missing exact source receipt")
        q=query_bytes(r.query)
        require(q==query_bytes(poles[i]),"row/physical bank mismatch")
        records.append(RowDescriptor(i,j,receipt_commitment(r.receipt),digest(q)))
    return Manifest(anchor,registry.epoch,registry_commitment(registry),capacity,tuple(records))

def attest(manifest, trusted_anchor, registry, rows, poles):
    require(type(manifest) is Manifest and manifest.anchor==trusted_anchor,
            "trusted lineage/native/trace/source anchor mismatch")
    require(manifest==make_manifest(trusted_anchor,registry,rows,poles,manifest.capacity),
            "sidecar/authority/physical inventory mismatch")
    # Return stable opaque names, NOT row capabilities.
    return tuple(row_name(trusted_anchor.lineage,r.slot) for r in manifest.rows)

def attest_registry_extension(previous, old_registry, current_registry):
    """Old authority revision comes from trusted store; do not infer ancestry
    from a higher epoch or a new self-asserted manifest."""
    require(type(old_registry) is type(current_registry)
            and previous.registry_epoch==old_registry.epoch
            and previous.registry_sha==registry_commitment(old_registry)
            and old_registry.cap==current_registry.cap,"prior registry authority unavailable")
    before=tuple(old_registry._occ.items())
    after=tuple(current_registry._occ.items())
    require(len(after)>=len(before) and after[:len(before)]==before,
            "source occurrence revision history replaced")
    require(old_registry._revoked<=current_registry._revoked
            and current_registry._revoked<=current_registry._occ.keys(),
            "revoked occurrence revived")
    new_entries=len(after)-len(before)
    new_revocations=len(current_registry._revoked-old_registry._revoked)
    require(current_registry.epoch==old_registry.epoch+new_entries+new_revocations,
            "registry epoch mismatch")
    # Reconstruct the expected head updates from immutable append history.
    heads=dict(old_registry._source)
    for oid,r in after[len(before):]:
        require(type(r) is type(before[0][1]) if before else type(r) is type(next(iter(current_registry._occ.values()))),
                "typed appended occurrence")
        require(oid==r.occurrence_id,"source occurrence identity mismatch")
        k=(r.scope,r.source_id);past=heads.get(k);new=(r.revision,r.raw_sha)
        require(past is None or new[0]>past[0] or new==past,"stale/conflicting source revision")
        heads[k]=new
    require(heads==current_registry._source,"source head mismatch")

def refresh(previous, trusted_anchor,old_registry,registry,rows,poles):
    # Caller supplies a new externally trusted whole-bank/trace commitment,
    # and access to an immutable prior version of the authoritative Registry.
    attest_registry_extension(previous,old_registry,registry)
    require(previous.anchor.lineage==trusted_anchor.lineage and
        (previous.anchor.runtime,previous.anchor.writer,previous.anchor.reader,previous.anchor.tokenizer)
        ==(trusted_anchor.runtime,trusted_anchor.writer,trusted_anchor.reader,trusted_anchor.tokenizer),
        "lineage/source change")
    current=make_manifest(trusted_anchor,registry,rows,poles,previous.capacity)
    require(current.registry_epoch>=previous.registry_epoch and
        current.rows[:len(previous.rows)]==previous.rows and len(current.rows)>=len(previous.rows),
        "row reuse/reorder/recode or epoch rollback")
    # Equal epoch must retain same full registry commitment. This is still
    # conditional on the trusted source store supplying the exact prior revision.
    if current.registry_epoch==previous.registry_epoch:
        require(current.registry_sha==previous.registry_sha,"conflicting registry")
    return current

class Eligibility:
    """Derived immutable-epoch current proof lookup; no stored targets or votes."""
    def __init__(self,registry,rows):
        self.registry=registry; self.epoch=registry.epoch
        occurrences=registry._occ
        self.live=set(); span_keys={}
        for oid,r in occurrences.items():
            if oid not in registry._revoked and registry._source.get((r.scope,r.source_id))==(r.revision,r.raw_sha):
                self.live.add(oid)
                span_keys.setdefault((r.scope,r.source_id,r.revision,r.start,r.end),set()).add(r.key)
        self.live={oid for oid in self.live if len(span_keys[(occurrences[oid].scope,
                     occurrences[oid].source_id,occurrences[oid].revision,
                     occurrences[oid].start,occurrences[oid].end)])==1}
        role_keys={}
        for oid in self.live:
            r=occurrences[oid]
            role_keys.setdefault((r.scope,r.source_id,r.revision,r.raw_sha,r.role,r.source_class),set()).add(r.key)
        self.ambiguous={key for key,v in role_keys.items() if len(v)>1}
        self.by_key={}
        for i,row in enumerate(rows):
            if row.receipt.occurrence_id in self.live and occurrences[row.receipt.occurrence_id]==row.receipt:
                self.by_key.setdefault(row.receipt.key,[]).append(i)
        self.by_key={k:tuple(v) for k,v in self.by_key.items()}
    def eligible(self,r,reader=False):
        require(self.registry.epoch==self.epoch,"stale derived generation")
        existing=self.registry._occ.get(getattr(r,"occurrence_id",None))
        if existing is None or type(existing) is not type(r) or existing!=r or r.occurrence_id not in self.live:
            return ()
        if reader and (r.scope,r.source_id,r.revision,r.raw_sha,r.role,r.source_class) in self.ambiguous:
            return ()
        return self.by_key.get(r.key,())
