"""Bounded in-memory CA3 bank capsule feasibility reference.

No generic checkpoint loader, pickle, file execution or native restore hook.
Only four fixed CPU little-endian FP32 fields, source witness manifest, external
publication pin and independent trace/links anchor. Native trace tokens are
not part of this source-qualified sidecar. Full Flat restart is NOT implied.
"""
import hashlib, struct
from dataclasses import dataclass
import numpy as np
from reference import (Anchor, Manifest, make_manifest, attest, refresh,
                       digest, require, sha32)

FIELDS=("w_ca3_attractors","w_ca3_sdr","w_ca3_salience","sdr_column_usage")
MAX_ROWS=4096
MAX_BANK_BYTES=MAX_ROWS*(64+2048+1)*4+2048*4
MAX_AUTHORITY_BYTES=16*1024*1024

def shapes(n):
    require(type(n) is int and 0<=n<=MAX_ROWS,"bounded CA3 rows")
    return ((n,64),(n,2048),(n,),(2048,))

def bank_bytes(n):
    shapes(n)
    return n*(64+2048+1)*4+2048*4

def authority_budget(registry, maximum=MAX_AUTHORITY_BYTES):
    require(type(maximum) is int and 0<maximum<=MAX_AUTHORITY_BYTES,
            "bounded source authority budget")
    # Conservative represented fields: repeated raw bytes count each occurrence.
    total=0
    for r in registry._occ.values():
        total+=len(r.raw)+sum(len(s.encode("utf-8","strict"))+4
                   for s in (r.scope,r.source_id,r.occurrence_id,r.role,r.source_class,r.identity))+13
        require(total<=maximum,"source authority byte cap")
    # The source heads are part of the authority commitment as well.
    for scope,sid in registry._source:
        total+=len(scope.encode("utf-8","strict"))+len(sid.encode("utf-8","strict"))+44
        require(total<=maximum,"source authority head cap")
    return total

def checked_arrays(n, arrays):
    require(type(arrays) is tuple and len(arrays)==len(FIELDS),"fixed bank field inventory")
    for a,shape in zip(arrays,shapes(n)):
        require(type(a) is np.ndarray and a.dtype==np.dtype("<f4")
                and a.shape==shape and a.flags.c_contiguous
                and np.isfinite(a).all(),"exact finite CPU FP32 field")
    q,sdr,salience,usage=arrays
    if n:
        # Match the existing pilot unit-pole tolerance. No normalization.
        norm=np.linalg.norm(q.astype(np.float64),axis=1)
        require(bool(((norm>=.99999)&(norm<=1.00001)).all()),"nonunit pole")
    require(bool((sdr>=0).all()) and bool((usage>0).all()),"invalid CA3 SDR/usage")
    return arrays

def native_bank_digest(n, arrays):
    # Exact same digest contract as the pinned writer.Bank.digest: field
    # name, repr(tuple(shape)), contiguous native bytes in fixed order.
    checked_arrays(n,arrays)
    h=hashlib.sha256()
    for name,a in zip(FIELDS, arrays):
        h.update(name.encode());h.update(str(tuple(a.shape)).encode())
        h.update(memoryview(a).cast("B") if a.size else b"")
    return h.digest()

@dataclass(frozen=True)
class Capsule:
    manifest: Manifest
    bank: bytes
    def __post_init__(self):
        require(type(self.manifest) is Manifest and type(self.bank) is bytes
                and len(self.bank)==bank_bytes(len(self.manifest.rows)),
                "fixed bounded bank byte count")
    @property
    def sha(self):
        # Externally pinned digest, never accepted merely because stored with data.
        h=hashlib.sha256(b"lane1.ca3.capsule.v1\0")
        h.update(self.manifest.sha)
        h.update(struct.pack("<Q",len(self.bank)))
        h.update(self.bank)
        return h.digest()

@dataclass(frozen=True)
class Publication:
    lineage: bytes
    generation: int
    prior: bytes
    capsule: bytes
    owner: bytes # externally observed NON-BANK owner state; exact bank pin is separate
    def __post_init__(self):
        for v in (self.lineage,self.prior,self.capsule,self.owner):sha32(v)
        require(type(self.generation) is int and 0<=self.generation<2**64,"publication sequence")
    @property
    def sha(self):
        return digest(b"lane1.ca3.publication.v1\0"+self.lineage+struct.pack("<Q",self.generation)
                      +self.prior+self.capsule+self.owner)

def encode(anchor,registry,rows,arrays,capacity=MAX_ROWS):
    require(type(rows) is tuple and len(rows)<=capacity,"bounded owned rows")
    authority_budget(registry)
    n=len(rows)
    checked_arrays(n,arrays)
    require(native_bank_digest(n,arrays)==anchor.bank,"trusted bank pin mismatch")
    manifest=make_manifest(anchor,registry,rows,arrays[0],capacity)
    # One single packed physical bank copy. Metadata contains no vector payload.
    # No dtype coercion or response/trace ID field.
    return Capsule(manifest,b"".join(a.tobytes() for a in arrays))

def view_capsule(capsule, trusted_publication, trusted_anchor,
                 registry, rows, *, current_owner, current_trace, trusted_row_type=None):
    """Validation and read-only views. Explicit external trusted publication
    and current authenticated trace/links/owner pin required. No file parsing.
    """
    require(type(capsule) is Capsule and type(trusted_publication) is Publication,
            "typed capsule and external publication")
    require(trusted_publication.capsule==capsule.sha and trusted_publication.lineage==trusted_anchor.lineage
            and trusted_publication.owner==current_owner and current_trace==trusted_anchor.trace,
            "external trust/owner/trace mismatch")
    require(capsule.manifest.anchor==trusted_anchor,"source or native anchor mismatch")
    authority_budget(registry)
    n=len(capsule.manifest.rows)
    expected=bank_bytes(n)
    require(len(capsule.bank)==expected and expected<=MAX_BANK_BYTES,"bank geometry/size")
    arrays=[];offset=0
    for shape in shapes(n):
        count=1
        for dim in shape:count*=dim
        arrays.append(np.frombuffer(capsule.bank,dtype="<f4",count=count,offset=offset).reshape(shape))
        offset+=count*4
    require(offset==expected,"trailing bytes")
    arrays=tuple(arrays)
    checked_arrays(n,arrays)
    # Reconstruct only detached metadata from source authority and actual bytes.
    # No persisted authorization lease. No actual tensor owner mutation.
    require(native_bank_digest(n,arrays)==trusted_anchor.bank,"native bank mismatch")
    if rows is None:
        # Optional trusted caller supplies the pinned PoleRow constructor, not a
        # type name or callable embedded in bytes. Queries borrow immutable
        # payload views; no additional vector storage.
        require(isinstance(trusted_row_type,type),"trusted PoleRow constructor required")
        occurrences=tuple(registry._occ.values())
        built=[]
        for i,desc in enumerate(capsule.manifest.rows):
            require(desc.occurrence_ordinal<len(occurrences),"missing authority occurrence")
            built.append(trusted_row_type(occurrences[desc.occurrence_ordinal],arrays[0][i]))
        rows=tuple(built)
    require(attest(capsule.manifest,trusted_anchor,registry,rows,arrays[0]) is not None,
            "source witness mismatch")
    return arrays,rows

class Head:
    """Single-thread detached CAS publication model; no durable file transaction.

    The caller must externally authenticate successor owner/source state and
    provide immutable prior Registry revision. No disk crash/restart guarantee.
    """
    def __init__(self, capsule, publication, anchor, registry, rows, *, current_owner,current_trace):
        require(publication.generation==0 and publication.prior==bytes(32),"initial generation")
        view_capsule(capsule,publication,anchor,registry,rows,
                     current_owner=current_owner,current_trace=current_trace)
        self._head=(capsule,publication)
    @property
    def state(self):return self._head
    def commit(self, expected, capsule, publication, anchor, old_registry, registry, rows, *, current_owner,current_trace,inject=False):
        old,prior=self._head
        require(type(expected) is bytes and expected==prior.sha and
                publication.prior==prior.sha and publication.generation==prior.generation+1
                and publication.lineage==prior.lineage,"stale or foreign CAS publication")
        arrays,_=view_capsule(capsule,publication,anchor,registry,rows,
                            current_owner=current_owner,current_trace=current_trace)
        candidate=refresh(old.manifest,anchor,old_registry,registry,rows,arrays[0])
        require(candidate==capsule.manifest,"unqualified sidecar successor")
        for r in rows[len(old.manifest.rows):]:
            require(registry.current(r.receipt),"appended row without current witness")
        if inject:raise RuntimeError("before-publication control")
        self._head=(capsule,publication) # single immutable reference replacement
        return publication.sha
