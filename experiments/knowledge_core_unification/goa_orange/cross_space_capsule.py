"""Cold ranked-atlas manifest: queries + expected digests, never copied facts.

A capsule is a compact recomputation recipe and integrity check, NOT a
proof of ownership/currentness or execution authority. Cold restore
re-opens the authoritative HKB support queries, checks every expected
frame and support digest, and recomputes all FIT/CAL rank qualification
before publishing a candidate map. Prepared in-process proofs cannot be
serialized or restored through this interface.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from hashlib import sha256
import zlib

from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,decode,encode,keys,name,require
from .cross_space import Atlas,RegionSpec,extract
from .cross_space_ranked import RankedAtlasMap,align_ranked,_support_region
from .exact_scope import point_manifest,exact_region_equal,exact_region_sha


MAGIC=b"GOARANK2"
VERSION="goa.ranked-capsule.v2"
MAX_RAW=16<<20
LEVEL=6


def _digest(raw):
    return sha256(raw).hexdigest()


def _hex(value):
    require(type(value)is str and len(value)==64 and
            all(c in "0123456789abcdef"for c in value),"exact SHA256")
    return value


def _spec(region):
    s=region.spec
    return dict(key=s.key,scope=s.scope,context=s.context,time=s.time,
                labels=s.labels,queries=[dict(packet=decode(r.packet),
                    packet_sha=_digest(r.packet),expected_frame_sha=_digest(r.frame.wire()))
                    for r in region.receipts],expected_region_sha=region.digest,expected_exact_region_sha=exact_region_sha(region))


def manifest(atlas,map_):
    """No frame bodies, source facts, prepared proof or numeric parameters."""
    require(type(atlas)is Atlas and type(map_)is RankedAtlasMap,"typed atlas and ranked map")
    union=map_.fit_anchors+map_.validation_anchors
    a=_support_region(atlas.region(map_.source_support.spec.key),union)
    b=_support_region(atlas.region(map_.target_support.spec.key),union)
    require((a.digest,b.digest)==(map_.source_support.digest,map_.target_support.digest)
            and exact_region_equal(a,map_.source_support)and exact_region_equal(b,map_.target_support)
            and all(point_manifest(atlas.region(r.spec.key).point(k))==point_manifest(r.point(k))
                    for r in (a,b)for k in union),"map exact support snapshot mismatch")
    return dict(version=VERSION,namespace=atlas.namespace,
                source=_spec(a),target=_spec(b),
                fit_anchors=map_.fit_anchors,validation_anchors=map_.validation_anchors,
                expected_support_sha=map_.support_digest,expected_map_sha=map_.digest,
                expected_numeric_sha=map_.map.digest,
                policy=dict(ranks=map_.ranks,fractions=map_.fractions,kind=map_.kind,
                            selection=map_.selection,tolerance=map_.tolerance,
                            min_cal_coverage=map_.min_cal_coverage,min_gain=map_.min_gain),
                execution_permitted=False)


def _envelope(raw):
    require(type(raw)is bytes and 0<len(raw)<=MAX_RAW,"bounded canonical capsule")
    return MAGIC+sha256(raw).digest()+zlib.compress(raw,LEVEL)


def dump_ranked_capsule(atlas,map_):
    """A stale map may be archived, but it cannot restore as current."""
    raw=encode(manifest(atlas,map_))
    return _envelope(raw)


def full_receipt_baselines(atlas,map_):
    """Size comparators only; no authority or restore API for copied frames.

    Minimal receipt baseline = same manifest plus unique canonical exact
    HKB frame bodies (no duplicated derived geometry). Full numeric
    baseline additionally includes the exact factors/origin. Compare same
    JSON canonicalization + checksum + zlib level; both strong compressed
    controls retain factual receipt bodies that capsule intentionally omits.
    """
    doc=manifest(atlas,map_)
    receipts={}
    for region in (map_.source_support,map_.target_support):
        for r in region.receipts:
            receipts[_digest(r.packet)]=decode(r.frame.wire(),4<<20)
    minimal=dict(version="goa.ranked-full-receipts.baseline.v2",
                 manifest=doc,frames=[[k,v]for k,v in sorted(receipts.items())])
    numeric=dict(minimal,version="goa.ranked-full-numeric.baseline.v2",
                 numeric=dict(P=map_.map.P.tolist(),Q=map_.map.Q.tolist(),
                              origin=map_.map.origin.tolist(),kind=map_.map.kind,
                              requested_rank=map_.map.requested_rank,fraction=map_.map.fraction))
    return _envelope(encode(minimal)),_envelope(encode(numeric))


def _open(blob):
    require(type(blob)is bytes and len(MAGIC)+32<len(blob)<=MAX_RAW+65536
            and blob.startswith(MAGIC),"capsule envelope")
    stream=zlib.decompressobj()
    raw=stream.decompress(blob[len(MAGIC)+32:],MAX_RAW+1)
    require(stream.eof and not stream.unused_data and not stream.unconsumed_tail
            and 0<len(raw)<=MAX_RAW,"bounded complete capsule")
    require(sha256(raw).digest()==blob[len(MAGIC):len(MAGIC)+32],"capsule checksum")
    doc=decode(raw,MAX_RAW)
    require(encode(doc)==raw,"canonical manifest bytes")
    keys(doc,"version namespace source target fit_anchors validation_anchors expected_support_sha expected_map_sha expected_numeric_sha policy execution_permitted")
    require(doc["version"]==VERSION and doc["execution_permitted"]is False,
            "capsule version and no authority")
    name(doc["namespace"])
    for k in ("expected_support_sha","expected_map_sha","expected_numeric_sha"):
        _hex(doc[k])
    return doc,len(raw)


def _parse_spec(value):
    keys(value,"key scope context time labels queries expected_region_sha expected_exact_region_sha")
    expected=_hex(value["expected_region_sha"]);exact=_hex(value["expected_exact_region_sha"])
    require(type(value["queries"])is list and 0<len(value["queries"])<=4096
            and type(value["labels"])is list,"bounded query manifest")
    packets=[];frames={}
    for row in value["queries"]:
        keys(row,"packet packet_sha expected_frame_sha")
        p=encode(row["packet"])
        require(_digest(p)==_hex(row["packet_sha"]),"query digest")
        q=Query.parse(p)
        require(q.wire()==p and len(q.orientations)==1 and
                (q.scope,q.context,q.time)==(value["scope"],value["context"],value["time"]),
                "canonical scoped single orientation")
        require(p not in frames,"unique query")
        packets.append(p);frames[p]=_hex(row["expected_frame_sha"])
    require(packets==sorted(packets),"canonical query order")
    return (RegionSpec(value["key"],value["scope"],value["context"],value["time"],
                       tuple(value["labels"]),tuple(packets)),frames,expected,exact)


@dataclass(frozen=True)
class CapsuleRestore:
    status:str
    map:RankedAtlasMap|None=None
    support_atlas:Atlas|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    raw_manifest_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)


def restore_ranked_capsule(body,blob):
    """Authoritative current HKB read + complete FIT/CAL recomputation.

    May restore into a fresh exact HKB owner from its own authorized
    snapshot. Does not restore prepared proof or factual permissions.
    Relevant source mutation or forged digest/policy fails closed.
    """
    require(type(body)is KnowledgeBody,"explicit actual HKB owner")
    try:
        doc,raw_size=_open(blob)
        source,sf,sd,se=_parse_spec(doc["source"])
        target,tf,td,te=_parse_spec(doc["target"])
        require(source.key!=target.key and source.scope==target.scope
                and len(source.packets)+len(target.packets)<=4096,"two bounded distinct regions")
        require(type(doc["fit_anchors"])is list and type(doc["validation_anchors"])is list,
                "explicit anchor sets")
        fit=tuple(_hex(k)for k in doc["fit_anchors"])
        cal=tuple(_hex(k)for k in doc["validation_anchors"])
        require(3<=len(fit)<=128 and 2<=len(cal)<=128 and
                len(set(fit))==len(fit)and len(set(cal))==len(cal)and not set(fit)&set(cal),
                "disjoint bounded FIT and CAL")
        policy=doc["policy"]
        keys(policy,"ranks fractions kind selection tolerance min_cal_coverage min_gain")
        require(type(policy["ranks"])is list and type(policy["fractions"])is list,
                "explicit rank grid")
        # Validate policy before reading. align_ranked independently
        # validates it again during exact reconstruction.
        ranks=tuple(policy["ranks"]);fractions=tuple(policy["fractions"])
        require(0<len(ranks)<=16 and 0<len(fractions)<=16
                and all(type(k)is int and 1<=k<=min(len(source.labels),len(target.labels))*2 for k in ranks)
                and len(set(ranks))==len(ranks)
                and all(type(f)in (int,float)and 0<=f<=1 for f in fractions)
                and len(set(fractions))==len(fractions)
                and policy["kind"]in ("ridge","isometry")and policy["selection"]in ("best","compact")
                and (policy["kind"]!="isometry"or fractions==(0.,))
                and type(policy["tolerance"])in (int,float)and 0<policy["tolerance"]<1e100
                and type(policy["min_cal_coverage"])in (int,float)and 0<policy["min_cal_coverage"]<=1
                and type(policy["min_gain"])in (int,float)and 0<=policy["min_gain"]<1,
                "bounded rank/CAL policy")
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError,zlib.error):
        return CapsuleRestore("invalid_capsule")
    if body._owner.namespace!=doc["namespace"]:
        return CapsuleRestore("foreign_owner_namespace",raw_manifest_bytes=raw_size)
    atlas=extract(body,(source,target))
    common=dict(hkb_calls=atlas.hkb_calls,hkb_inspected=atlas.hkb_inspected,raw_manifest_bytes=raw_size)
    a,b=atlas.region(source.key),atlas.region(target.key)
    if ((a.digest,b.digest)!=(sd,td)or (exact_region_sha(a),exact_region_sha(b))!=(se,te)or
            any(_digest(r.frame.wire())!=expected.get(r.packet)for region,expected in ((a,sf),(b,tf))
                for r in region.receipts)):
        return CapsuleRestore("stale_support_hkb",**common)
    try:
        check=align_ranked(atlas,source.key,target.key,fit_anchors=fit,validation_anchors=cal,
             ranks=ranks,fractions=fractions,kind=policy["kind"],selection=policy["selection"],
             tolerance=policy["tolerance"],min_cal_coverage=policy["min_cal_coverage"],min_gain=policy["min_gain"])
    except (ValueError,TypeError,KeyError,ArithmeticError):
        return CapsuleRestore("unqualified_map",**common)
    m=check.candidate
    if (m is None or m.support_digest!=doc["expected_support_sha"]
            or m.digest!=doc["expected_map_sha"]or m.map.digest!=doc["expected_numeric_sha"]):
        return CapsuleRestore("unqualified_map",**common)
    return CapsuleRestore("current_candidate_only",m,atlas,**common)


if __name__=="__main__":
    # Detached worker: accepts a separately authorized HKB snapshot and
    # capsule, recomputes rather than deserializing a numeric map.
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument("--body",type=Path,required=True)
    p.add_argument("--capsule",type=Path,required=True)
    a=p.parse_args()
    owner=KnowledgeBody.restore(a.body.read_bytes())
    r=restore_ranked_capsule(owner,a.capsule.read_bytes())
    print(json.dumps(dict(status=r.status,hkb_calls=r.hkb_calls,hkb_inspected=r.hkb_inspected,
            support_digest=None if r.map is None else r.map.support_digest,
            map_digest=None if r.map is None else r.map.digest,
            numeric_digest=None if r.map is None else r.map.map.digest,
            execution_permitted=False),sort_keys=True))
