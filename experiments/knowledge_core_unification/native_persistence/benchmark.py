import ast,sys,types,hashlib,time,resource,json,struct
from dataclasses import dataclass,replace
from copy import deepcopy
from pathlib import Path
import numpy as np
B=Path("knowledge-core-unification-20261229")
def exact(path,want):
    data=path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==want
    return data.decode()
reg_src=exact(B/"pole_writer/pilot_scope.py","cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa")
panel_src=exact(B/"native_pilot/role_source_panel.py","500ceb76242312c5dfd5558abe04a7ac5323f3b7307b3a87f46948cdc90a4cdd")
ref_src=exact(B/"native_sidecar/reference.py","5495b33bd167e0a2ea0193e272caf36e7934751e0bc3be838c1234317aa276db")
capsule_src="\"\"\"Bounded in-memory CA3 bank capsule feasibility reference.\n\nNo generic checkpoint loader, pickle, file execution or native restore hook.\nOnly four fixed CPU little-endian FP32 fields, source witness manifest, external\npublication pin and independent trace/links anchor. Native trace tokens are\nnot part of this source-qualified sidecar. Full Flat restart is NOT implied.\n\"\"\"\nimport hashlib, struct\nfrom dataclasses import dataclass\nimport numpy as np\nfrom reference import (Anchor, Manifest, make_manifest, attest, refresh,\n                       digest, require, sha32)\n\nFIELDS=(\"w_ca3_attractors\",\"w_ca3_sdr\",\"w_ca3_salience\",\"sdr_column_usage\")\nMAX_ROWS=4096\nMAX_BANK_BYTES=MAX_ROWS*(64+2048+1)*4+2048*4\nMAX_AUTHORITY_BYTES=16*1024*1024\n\ndef shapes(n):\n    require(type(n) is int and 0<=n<=MAX_ROWS,\"bounded CA3 rows\")\n    return ((n,64),(n,2048),(n,),(2048,))\n\ndef bank_bytes(n):\n    shapes(n)\n    return n*(64+2048+1)*4+2048*4\n\ndef authority_budget(registry, maximum=MAX_AUTHORITY_BYTES):\n    require(type(maximum) is int and 0<maximum<=MAX_AUTHORITY_BYTES,\n            \"bounded source authority budget\")\n    # Conservative represented fields: repeated raw bytes count each occurrence.\n    total=0\n    for r in registry._occ.values():\n        total+=len(r.raw)+sum(len(s.encode(\"utf-8\",\"strict\"))+4\n                   for s in (r.scope,r.source_id,r.occurrence_id,r.role,r.source_class,r.identity))+13\n        require(total<=maximum,\"source authority byte cap\")\n    # The source heads are part of the authority commitment as well.\n    for scope,sid in registry._source:\n        total+=len(scope.encode(\"utf-8\",\"strict\"))+len(sid.encode(\"utf-8\",\"strict\"))+44\n        require(total<=maximum,\"source authority head cap\")\n    return total\n\ndef checked_arrays(n, arrays):\n    require(type(arrays) is tuple and len(arrays)==len(FIELDS),\"fixed bank field inventory\")\n    for a,shape in zip(arrays,shapes(n)):\n        require(type(a) is np.ndarray and a.dtype==np.dtype(\"<f4\")\n                and a.shape==shape and a.flags.c_contiguous\n                and np.isfinite(a).all(),\"exact finite CPU FP32 field\")\n    q,sdr,salience,usage=arrays\n    if n:\n        # Match the existing pilot unit-pole tolerance. No normalization.\n        norm=np.linalg.norm(q.astype(np.float64),axis=1)\n        require(bool(((norm>=.99999)&(norm<=1.00001)).all()),\"nonunit pole\")\n    require(bool((sdr>=0).all()) and bool((usage>0).all()),\"invalid CA3 SDR/usage\")\n    return arrays\n\ndef native_bank_digest(n, arrays):\n    # Exact same digest contract as the pinned writer.Bank.digest: field\n    # name, repr(tuple(shape)), contiguous native bytes in fixed order.\n    checked_arrays(n,arrays)\n    h=hashlib.sha256()\n    for name,a in zip(FIELDS, arrays):\n        h.update(name.encode());h.update(str(tuple(a.shape)).encode())\n        h.update(memoryview(a).cast(\"B\") if a.size else b\"\")\n    return h.digest()\n\n@dataclass(frozen=True)\nclass Capsule:\n    manifest: Manifest\n    bank: bytes\n    def __post_init__(self):\n        require(type(self.manifest) is Manifest and type(self.bank) is bytes\n                and len(self.bank)==bank_bytes(len(self.manifest.rows)),\n                \"fixed bounded bank byte count\")\n    @property\n    def sha(self):\n        # Externally pinned digest, never accepted merely because stored with data.\n        h=hashlib.sha256(b\"lane1.ca3.capsule.v1\\0\")\n        h.update(self.manifest.sha)\n        h.update(struct.pack(\"<Q\",len(self.bank)))\n        h.update(self.bank)\n        return h.digest()\n\n@dataclass(frozen=True)\nclass Publication:\n    lineage: bytes\n    generation: int\n    prior: bytes\n    capsule: bytes\n    owner: bytes # externally observed NON-BANK owner state; exact bank pin is separate\n    def __post_init__(self):\n        for v in (self.lineage,self.prior,self.capsule,self.owner):sha32(v)\n        require(type(self.generation) is int and 0<=self.generation<2**64,\"publication sequence\")\n    @property\n    def sha(self):\n        return digest(b\"lane1.ca3.publication.v1\\0\"+self.lineage+struct.pack(\"<Q\",self.generation)\n                      +self.prior+self.capsule+self.owner)\n\ndef encode(anchor,registry,rows,arrays,capacity=MAX_ROWS):\n    require(type(rows) is tuple and len(rows)<=capacity,\"bounded owned rows\")\n    authority_budget(registry)\n    n=len(rows)\n    checked_arrays(n,arrays)\n    require(native_bank_digest(n,arrays)==anchor.bank,\"trusted bank pin mismatch\")\n    manifest=make_manifest(anchor,registry,rows,arrays[0],capacity)\n    # One single packed physical bank copy. Metadata contains no vector payload.\n    # No dtype coercion or response/trace ID field.\n    return Capsule(manifest,b\"\".join(a.tobytes() for a in arrays))\n\ndef view_capsule(capsule, trusted_publication, trusted_anchor,\n                 registry, rows, *, current_owner, current_trace, trusted_row_type=None):\n    \"\"\"Validation and read-only views. Explicit external trusted publication\n    and current authenticated trace/links/owner pin required. No file parsing.\n    \"\"\"\n    require(type(capsule) is Capsule and type(trusted_publication) is Publication,\n            \"typed capsule and external publication\")\n    require(trusted_publication.capsule==capsule.sha and trusted_publication.lineage==trusted_anchor.lineage\n            and trusted_publication.owner==current_owner and current_trace==trusted_anchor.trace,\n            \"external trust/owner/trace mismatch\")\n    require(capsule.manifest.anchor==trusted_anchor,\"source or native anchor mismatch\")\n    authority_budget(registry)\n    n=len(capsule.manifest.rows)\n    expected=bank_bytes(n)\n    require(len(capsule.bank)==expected and expected<=MAX_BANK_BYTES,\"bank geometry/size\")\n    arrays=[];offset=0\n    for shape in shapes(n):\n        count=1\n        for dim in shape:count*=dim\n        arrays.append(np.frombuffer(capsule.bank,dtype=\"<f4\",count=count,offset=offset).reshape(shape))\n        offset+=count*4\n    require(offset==expected,\"trailing bytes\")\n    arrays=tuple(arrays)\n    checked_arrays(n,arrays)\n    # Reconstruct only detached metadata from source authority and actual bytes.\n    # No persisted authorization lease. No actual tensor owner mutation.\n    require(native_bank_digest(n,arrays)==trusted_anchor.bank,\"native bank mismatch\")\n    if rows is None:\n        # Optional trusted caller supplies the pinned PoleRow constructor, not a\n        # type name or callable embedded in bytes. Queries borrow immutable\n        # payload views; no additional vector storage.\n        require(isinstance(trusted_row_type,type),\"trusted PoleRow constructor required\")\n        occurrences=tuple(registry._occ.values())\n        built=[]\n        for i,desc in enumerate(capsule.manifest.rows):\n            require(desc.occurrence_ordinal<len(occurrences),\"missing authority occurrence\")\n            built.append(trusted_row_type(occurrences[desc.occurrence_ordinal],arrays[0][i]))\n        rows=tuple(built)\n    require(attest(capsule.manifest,trusted_anchor,registry,rows,arrays[0]) is not None,\n            \"source witness mismatch\")\n    return arrays,rows\n\nclass Head:\n    \"\"\"Single-thread detached CAS publication model; no durable file transaction.\n\n    The caller must externally authenticate successor owner/source state and\n    provide immutable prior Registry revision. No disk crash/restart guarantee.\n    \"\"\"\n    def __init__(self, capsule, publication, anchor, registry, rows, *, current_owner,current_trace):\n        require(publication.generation==0 and publication.prior==bytes(32),\"initial generation\")\n        view_capsule(capsule,publication,anchor,registry,rows,\n                     current_owner=current_owner,current_trace=current_trace)\n        self._head=(capsule,publication)\n    @property\n    def state(self):return self._head\n    def commit(self, expected, capsule, publication, anchor, old_registry, registry, rows, *, current_owner,current_trace,inject=False):\n        old,prior=self._head\n        require(type(expected) is bytes and expected==prior.sha and\n                publication.prior==prior.sha and publication.generation==prior.generation+1\n                and publication.lineage==prior.lineage,\"stale or foreign CAS publication\")\n        arrays,_=view_capsule(capsule,publication,anchor,registry,rows,\n                            current_owner=current_owner,current_trace=current_trace)\n        candidate=refresh(old.manifest,anchor,old_registry,registry,rows,arrays[0])\n        require(candidate==capsule.manifest,\"unqualified sidecar successor\")\n        for r in rows[len(old.manifest.rows):]:\n            require(registry.current(r.receipt),\"appended row without current witness\")\n        if inject:raise RuntimeError(\"before-publication control\")\n        self._head=(capsule,publication) # single immutable reference replacement\n        return publication.sha\n"
g=dict(np=np,dataclass=dataclass,hashlib=hashlib)
nodes=[n for n in ast.parse(reg_src).body if getattr(n,"name",None) in ("name","LiteralOccurrence","Registry","PoleRow")]
exec(compile(ast.Module(body=nodes,type_ignores=[]),"<exact Registry source>","exec"),g)
R,O,P=g["Registry"],g["LiteralOccurrence"],g["PoleRow"]
def module(name,source):
    m=types.ModuleType(name);sys.modules[name]=m
    exec(compile(source,"<"+name+">","exec"),vars(m))
    return m
ref=module("reference",ref_src);panel=module("actual_panel",panel_src);c=module("capsule",capsule_src)
def H(x):return hashlib.sha256(x).digest()
pin_owner=H(b"nonbank test owner")
trace_pin=H(b"external trace/link pin")
def qvec(i):
    v=np.zeros(64,dtype=np.float32);v[i%64]=1.;v[(i+7)%64]=-0.
    return np.frombuffer(v.tobytes(),dtype=np.float32)
def arrays(rows):
    n=len(rows);q=np.stack([r.query for r in rows]) if n else np.empty((0,64),np.float32)
    s=np.zeros((n,2048),np.float32)
    for i in range(n):s[i,i%2048]=1.
    sal=np.ones(n,np.float32);usage=np.ones(2048,np.float32)
    return (q,s,sal,usage)
def anchor(label,arr):
    return ref.Anchor(H(label),H(b"runtime"),H(b"writer"),H(b"reader"),H(b"tokenizer"),
                      c.native_bank_digest(len(arr[0]),arr),trace_pin)
def publish(caps,generation,prior):
    return c.Publication(caps.manifest.anchor.lineage,generation,prior,caps.sha,pin_owner)
checked=0
def rejects(fn):
    global checked
    try:fn()
    except (ValueError,RuntimeError):checked+=1;return
    raise AssertionError("unexpected admission")
def check_roundtrip(label,r,rows):
    arr=arrays(rows);a=anchor(label,arr)
    t=time.perf_counter();caps=c.encode(a,r,rows,arr);elapsed=time.perf_counter()-t
    pub=publish(caps,0,bytes(32))
    t=time.perf_counter()
    views,rebuilt=c.view_capsule(caps,pub,a,r,None,current_owner=pin_owner,current_trace=trace_pin,trusted_row_type=P)
    opened=time.perf_counter()-t
    assert all(v.tobytes()==raw.tobytes() and not v.flags.writeable for v,raw in zip(views,arr))
    assert all(x.receipt==y.receipt and x.query.tobytes()==y.query.tobytes()
               and np.shares_memory(x.query,views[0]) for x,y in zip(rebuilt,rows))
    assert ref.attest(caps.manifest,a,r,rebuilt,views[0])==ref.attest(caps.manifest,a,r,rows,arr[0])
    print(json.dumps(dict(stage=label.decode(),rows=len(rows),occurrences=len(r._occ),
                      bank_bytes=len(caps.bank),descriptor_bytes=len(caps.manifest.commitment_bytes()),
                      authority_bytes=c.authority_budget(r),encode_ms=elapsed*1000,
                      view_attest_ms=opened*1000,payload_sha=caps.sha.hex(),
                      exact_four=True,rebuilt_views_no_copy=True)),flush=True)
    return arr,a,caps,pub
# Original A2939 source declarations only; synthetic field values, no acquired checkpoint read.
r=R();events=panel.panel()
for e in events:
    for o in e.occurrences:r.add(panel.receipt(e,o,O))
train=[e for e in events if e.split=="train"]
rows=tuple(P(panel.receipt(e,e.selected(),O),qvec(i%4)) for i,e in enumerate(train))
arr,a,caps,pub=check_roundtrip(b"actual_panel_source_only",r,rows)
args=dict(current_owner=pin_owner,current_trace=trace_pin)
head=c.Head(caps,pub,a,r,rows,**args)
rejects(lambda:c.view_capsule(caps,pub,a,r,rows,current_owner=H(b"foreign"),current_trace=trace_pin))
rejects(lambda:c.view_capsule(caps,pub,a,r,rows,current_owner=pin_owner,current_trace=H(b"changed trace")))
rejects(lambda:c.view_capsule(caps,replace(pub,capsule=H(b"foreign cap")),a,r,rows,**args))
rejects(lambda:c.Capsule(caps.manifest,caps.bank+b"x"))
badbytes=bytearray(caps.bank);badbytes[0]^=1
rejects(lambda:c.view_capsule(c.Capsule(caps.manifest,bytes(badbytes)),pub,a,r,rows,**args))
rejects(lambda:c.view_capsule(caps,pub,replace(a,reader=H(b"wrong")),r,rows,**args))
rejects(lambda:c.view_capsule(caps,pub,a,r,rows[::-1],**args))
rejects(lambda:c.authority_budget(r,100))
rejects(lambda:c.encode(a,r,rows,(arr[0].astype(np.float64),*arr[1:])))
rejects(lambda:c.encode(a,r,rows,(arr[0][:,::-1],*arr[1:])))
badq=arr[0].copy();badq[0,7]=0. # signed zero must not silently change
rejects(lambda:c.encode(a,r,rows,(badq,*arr[1:])))
old_registry=deepcopy(r);prior=head.state
r.revoke(rows[0].receipt.occurrence_id)
fresh=replace(rows[0].receipt,occurrence_id="new-proof-v1",revision=1)
r.add(fresh)
newrows=rows+(P(fresh,qvec(0)),)
newarr=arrays(newrows);newa=replace(a,bank=c.native_bank_digest(len(newrows),newarr))
newcaps=c.encode(newa,r,newrows,newarr);newpub=publish(newcaps,1,pub.sha)
rejects(lambda:head.commit(H(b"stale"),newcaps,newpub,newa,old_registry,r,newrows,**args))
rejects(lambda:head.commit(pub.sha,newcaps,newpub,newa,old_registry,r,newrows,**args,inject=True))
assert head.state==prior
newpin=head.commit(pub.sha,newcaps,newpub,newa,old_registry,r,newrows,**args)
assert newpin==newpub.sha and newcaps.manifest.rows[:-1]==caps.manifest.rows
assert head.state==(newcaps,newpub) and not ref.Eligibility(r,newrows).eligible(rows[0].receipt)
rejects(lambda:head.commit(pub.sha,newcaps,newpub,newa,old_registry,r,newrows,**args))
# A newly appended stale receipt may not promote; existing historical rows stay.
before=deepcopy(r);stale=rows[0];rr=newrows+(stale,)
aa=arrays(rr);na=replace(a,bank=c.native_bank_digest(len(rr),aa));nc=c.encode(na,r,rr,aa)
npub=publish(nc,2,newpub.sha)
rejects(lambda:head.commit(newpub.sha,nc,npub,na,before,r,rr,**args))
assert head.state==(newcaps,newpub)
# Explicit forged revived history at a higher epoch is refused even with new local capsule.
revived=deepcopy(r);revived._revoked.clear();revived.epoch+=1
revived_caps=c.encode(newa,revived,newrows,newarr);revived_pub=publish(revived_caps,2,newpub.sha)
rejects(lambda:head.commit(newpub.sha,revived_caps,revived_pub,newa,before,revived,newrows,**args))
assert head.state==(newcaps,newpub)
print(json.dumps(dict(stage="controls",rejects=checked,atomic_abort=True,exact_retry=True,
          stale_rows_preserved=True,revived_rejected=True,status="PASS")),flush=True)
# Independent synthetic scale cap, no observed neural state implied.
big=R(cap=8192);large=[]
for i in range(4096):
    x=f"literal-{i%128:03d}";raw=(x+" observed").encode()
    o=O("scope",f"id-{i}",0,f"occ-{i}",raw,0,len(x),"role","class",x)
    big.add(o);large.append(P(o,qvec(i)))
check_roundtrip(b"synthetic4096",big,tuple(large))
print(json.dumps(dict(stage="terminal",status="PASS",peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        capsule_source_sha=H(capsule_src.encode()).hex())),flush=True)
