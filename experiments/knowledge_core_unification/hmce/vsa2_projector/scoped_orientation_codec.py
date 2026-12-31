"""Optional exact dictionary codec for a v2 scoped orientation bank snapshot.

This is a storage/transport encoding, NOT a new bank schema or digest.
Every source/group/label row and order is kept. The expanded canonical v2
bytes must match an independently supplied trusted v2 digest; checksum
and dictionary consistency alone are not authentication.
"""
from __future__ import annotations
from hashlib import sha256
import json
import math
from .scoped_orientation_bank import OrientationBank,VERSION as BANK_VERSION

VERSION="vsa2.scoped-role-orientation-bank.compact.v1"
MAX_BYTES=16*1024*1024
MAX_EXPANDED_BYTES=32*1024*1024
MAX_ENTRIES=64
MAX_VIEWS=65536
MAX_REFS=262144


def _dump(o):
    return json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False)


def _sha(o):
    return sha256(_dump(o).encode()).hexdigest()


def _pin(x):
    if type(x) is not str or len(x)!=64 or any(c not in "0123456789abcdef" for c in x):
        raise ValueError("trusted v2 snapshot digest required")
    return x


def _view(v):
    if type(v) is not list or len(v)!=24 or any(
        type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1+1e-8 for x in v):
        raise ValueError("bounded finite 24D dictionary view")
    # Keep exact canonical representation including -0.0 rather than
    # comparing floats by Python equality: reconstructed wire bytes matter.
    return _dump(v)


def _entry(e):
    if type(e) is not dict or set(e)!={"context","model","groups","sources","anchors","calibration"}:
        raise ValueError("compact v2 entry structure")
    model=e["model"]
    if type(model) is not dict or type(model.get("pair")) is not dict:
        raise ValueError("compact v2 paired model")
    support=model["pair"].get("support")
    if type(support) is not list:
        raise ValueError("compact support references")
    for k in ("anchors","calibration"):
        rows=e[k]
        if type(rows) is not list or any(type(r) is not dict or "view" not in r for r in rows):
            raise ValueError("compact witness row references")
    return support,e["anchors"],e["calibration"]


def encode(bank):
    if type(bank) is not OrientationBank or BANK_VERSION!="vsa2.scoped-role-orientation-bank.v2":
        raise TypeError("exact v2 orientation bank required")
    snapshot=bank.snapshot()
    if len(snapshot.encode())>MAX_EXPANDED_BYTES:raise ValueError("v2 snapshot byte budget")
    payload=json.loads(snapshot)["payload"]
    entries=payload["entries"]
    if len(entries)>MAX_ENTRIES:raise ValueError("compact entry limit")
    pool=[];indices={};refs=0
    def intern(v):
        nonlocal refs
        refs+=1
        if refs>MAX_REFS:raise ValueError("compact reference limit")
        key=_view(v)
        if key not in indices:
            if len(pool)>=MAX_VIEWS:raise ValueError("compact dictionary limit")
            indices[key]=len(pool);pool.append(v)
        return indices[key]
    # Global dictionary, canonical first-use order: sorted scope entries,
    # ordered pair support then anchor and calibration witness rows.
    for e in entries:
        support,anchors,cal=_entry(e)
        e["model"]["pair"]["support"]=[intern(v) for v in support]
        for row in anchors+cal:
            if row["view"] is not None:row["view"]=intern(row["view"])
    data={"version":VERSION,"bank_version":BANK_VERSION,
          "v2_digest":sha256(snapshot.encode()).hexdigest(),"view_pool":pool,"entries":entries}
    blob=_dump({"payload":data,"sha256":_sha(data)})
    if len(blob.encode())>MAX_BYTES:raise ValueError("compact snapshot byte budget")
    return blob


def decode(blob,*,expected_digest):
    """Expand, verify independent trusted v2 digest, then perform v2 restore."""
    expected_digest=_pin(expected_digest)
    if type(blob) is not str or len(blob)>MAX_BYTES or len(blob.encode())>MAX_BYTES:
        raise ValueError("bounded compact snapshot bytes")
    doc=json.loads(blob)
    if type(doc) is not dict or set(doc)!={"payload","sha256"}:
        raise ValueError("compact envelope")
    data=doc["payload"]
    if (type(data) is not dict or set(data)!={"version","bank_version","v2_digest","view_pool","entries"}
        or data["version"]!=VERSION or data["bank_version"]!=BANK_VERSION
        or doc["sha256"]!=_sha(data) or data["v2_digest"]!=expected_digest):
        raise ValueError("compact checksum/version/digest pin mismatch")
    if blob!=_dump(doc):
        raise ValueError("noncanonical compact envelope")
    pool=data["view_pool"];entries=data["entries"]
    if type(pool) is not list or len(pool)>MAX_VIEWS or type(entries) is not list or len(entries)>MAX_ENTRIES:
        raise ValueError("compact dictionary/entry bounds")
    keys=[_view(v) for v in pool]
    if len(set(keys))!=len(keys):raise ValueError("duplicate compact dictionary view")
    seen=set();refs=0;expanded_bytes=0
    def resolve(i):
        nonlocal refs,expanded_bytes
        if type(i) is not int or not 0<=i<len(pool):
            raise ValueError("invalid compact reference")
        refs+=1;expanded_bytes+=len(keys[i])
        if refs>MAX_REFS or expanded_bytes>MAX_EXPANDED_BYTES:
            raise ValueError("expanded reference byte budget")
        if i not in seen:
            if i!=len(seen):raise ValueError("noncanonical dictionary first-use order")
            seen.add(i)
        return pool[i]
    for e in entries:
        support,anchors,cal=_entry(e)
        e["model"]["pair"]["support"]=[resolve(i) for i in support]
        for row in anchors+cal:
            if row["view"] is not None:row["view"]=resolve(row["view"])
    if len(seen)!=len(pool):raise ValueError("unreferenced compact dictionary view")
    v2={"version":BANK_VERSION,"entries":entries}
    expanded=_dump({"payload":v2,"sha256":_sha(v2)})
    if len(expanded.encode())>MAX_EXPANDED_BYTES:
        raise ValueError("expanded v2 byte budget")
    if sha256(expanded.encode()).hexdigest()!=expected_digest:
        raise ValueError("expanded bytes differ from trusted v2 digest")
    bank=OrientationBank.restore(expanded,expected_digest=expected_digest)
    if encode(bank)!=blob:
        raise ValueError("noncanonical compact roundtrip")
    return bank
