"""Exact scoped provenance comparison for Orange derived-side adapters.

Independent helper binds blanket region receipts AND each individual
point's packet/full-frame association. Equality uses actual canonical
bytes, not point-coordinate equality alone or packet SHA alone. Digests
are integrity checks, never current-source authority.
"""
from __future__ import annotations
from hashlib import sha256
import struct
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from .cross_space import Atlas,Region

def owner_matches(body,atlas):
    return type(body)is KnowledgeBody and type(atlas)is Atlas and body._owner.namespace==atlas.namespace

def _receipt(r):
    return r.packet,r.frame.wire()

def point_manifest(p):
    return (p.anchor,p.identity,tuple(struct.pack("<d",float(v))for v in p.coordinate),
            tuple(_receipt(r)for r in p.evidence))

def region_manifest(r):
    s=r.spec
    return ((s.key,s.scope,s.context,s.time,s.labels,s.packets),
            tuple(point_manifest(p)for p in r.points),r.refusals,tuple(_receipt(z)for z in r.receipts))

def exact_region_equal(a,b):
    return type(a)is Region and type(b)is Region and region_manifest(a)==region_manifest(b)

def exact_atlas_equal(a,b):
    return type(a)is Atlas and type(b)is Atlas and a.namespace==b.namespace and tuple(
        region_manifest(r)for r in a.regions)==tuple(region_manifest(r)for r in b.regions)

def _jsonable(value):
    # Domain separate bytes from strings/tuples. Hash large canonical
    # bytes individually, but exact_*_equal above compares actual bytes.
    if type(value)is bytes:return ["bytes_sha256",len(value),sha256(value).hexdigest()]
    if type(value)is tuple:return ["tuple",[_jsonable(v)for v in value]]
    if type(value)is str:return ["str",value]
    if type(value)is int:return ["int",value]
    raise ValueError("unrecognized exact scope manifest field")

def exact_region_sha(r):
    return sha256(encode(["goa.exact-region.v2",_jsonable(region_manifest(r))])).hexdigest()

def exact_atlas_sha(a):
    return sha256(encode(["goa.exact-atlas.v2",_jsonable((a.namespace,tuple(region_manifest(r)for r in a.regions)))])).hexdigest()
