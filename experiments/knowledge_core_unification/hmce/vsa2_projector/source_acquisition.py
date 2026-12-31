"""Opt-in source-qualified geometry acquisition owner; detached, single writer.

Witness digests and group independence remain caller declarations. This
owner rejects replay of a previously committed source digest or group even
after renaming, reprojection, context changes or snapshot restore. The
registry and candidate catalog publish atomically as one owner snapshot.
"""
from __future__ import annotations

from hashlib import sha256
import json

from .experience import Witness, DiscoveryPolicy, discover, morph_split, _hex
from .semantic_atlas import Catalog, Policy, Ref, Refused, _dump, _sha, _text

VERSION = "vsa2.source-acquisition-owner.v1"


def _limit(max_sources):
    if type(max_sources) is not int or not 1 <= max_sources <= 65536:
        raise ValueError("bounded source registry required")
    return max_sources


def _seal(catalog, max_sources, pins):
    data = {"version":VERSION, "catalog":json.loads(catalog.snapshot()),
            "max_sources":max_sources, "source_groups":sorted([list(p) for p in pins])}
    return _dump({"payload":data,"sha256":_sha(data)})


def _open(blob):
    doc=json.loads(blob); data=doc["payload"]
    if data["version"] != VERSION or doc["sha256"] != _sha(data):
        raise Refused("acquisition owner checksum/version")
    n=_limit(data["max_sources"])
    catalog=Catalog.restore(_dump(data["catalog"]))
    raw=data["source_groups"]
    if type(raw) is not list or len(raw)>n:
        raise Refused("source registry budget")
    pins=[]
    for row in raw:
        if type(row) is not list or len(row)!=2:
            raise Refused("source registry row")
        pins.append((_hex(row[0]),_hex(row[1])))
    if len({s for s,g in pins})!=len(pins) or len({g for s,g in pins})!=len(pins):
        raise Refused("duplicate source registry pin")
    used={g for ch in data["catalog"]["payload"]["charts"]+
                       data["catalog"]["payload"]["links"] for g in ch["groups"]}
    if not used.issubset({g for s,g in pins}):
        raise Refused("registry omits committed catalog group")
    if _seal(catalog,n,pins)!=_dump(doc):
        raise Refused("noncanonical acquisition owner")
    return catalog,n,tuple(pins)


class SourceQualifiedAcquisition:
    """Owns an initially empty atlas. Detached views cannot write its state.

    The registry consumes all submitted witnesses only when geometry actually
    changes; rejected or no-op attempts leave both states byte-identical.
    No eviction of source pins, and no reconstruction of legacy source IDs
    from lossy chart statistics. Not an authenticated external source ledger.
    """
    def __init__(self, namespace, *, catalog_policy=Policy(), max_sources=8192):
        self._blob=_seal(Catalog(namespace,catalog_policy),_limit(max_sources),())

    def snapshot(self):
        return self._blob

    def digest(self):
        return sha256(self._blob.encode()).hexdigest()

    def view(self):
        """Independent current Catalog for routing, historical reads or tests."""
        return _open(self._blob)[0]

    @classmethod
    def restore(cls, blob):
        catalog,n,pins=_open(blob)
        owner=cls(catalog.namespace,catalog_policy=catalog.policy,max_sources=n)
        owner._blob=_seal(catalog,n,pins)
        return owner

    def apply(self, operation, context, sensor, fit, cal, contrast, *,
              protect=(), protected_reads=(), policy=DiscoveryPolicy(), expected_digest,
              ref=None):
        if self.digest()!=expected_digest:
            raise Refused("stale acquisition owner")
        if operation not in ("discover","split","refine") or type(policy) is not DiscoveryPolicy:
            raise ValueError("qualified acquisition operation/policy")
        if (operation=="refine") != (type(ref) is Ref):
            raise ValueError("exact active reference required only for refinement")
        _text(context);_text(sensor)
        parts=(fit,cal,contrast,protect,protected_reads)
        if any(type(part) not in (tuple,list) for part in parts):
            raise Refused("bounded acquisition sequences required")
        if sum(map(len,parts))>policy.max_rows:
            raise Refused("acquisition row budget exceeded")
        fit,cal,contrast,protect,reads=map(tuple,parts)
        extra=[]
        for row in reads:
            if type(row) not in (tuple,list) or len(row)!=2:
                raise Refused("protected read requires raw observed Witness and path")
            w,roles=row
            if type(roles) not in (tuple,list) or not 1<=len(roles)<=8:
                raise Refused("bounded role path required")
            roles=tuple(_text(r) for r in roles)
            extra.append((w,roles))
        catalog,n,pins=_open(self._blob)
        groups={g for s,g in pins}; sources={s for s,g in pins}; staged=[]
        for w in fit+cal+contrast+protect+tuple(w for w,_ in extra):
            if (type(w) is not Witness or w.origin!="observed"
                    or w.context!=context or w.sensor!=sensor):
                raise Refused("scope-matched raw observed witness required")
            s,g=w.source_sha,_sha(w.group)
            if s in sources or g in groups:
                raise Refused("previously committed/duplicate source digest or group")
            sources.add(s);groups.add(g);staged.append((s,g))
        if len(pins)+len(staged)>n:
            raise Refused("source registry budget exhausted")
        before=catalog.digest()
        if operation=="refine":
            if ref not in catalog.active() or catalog.chart(ref).context!=context:
                raise Refused("active context-matched reference required")
            draft=catalog.fork()
            revised=draft.refine(ref,tuple(w.observation() for w in fit),
                                 tuple(w.observation() for w in cal),
                                 tuple(w.observation() for w in contrast),
                                 protected=tuple(w.observation() for w in protect))
            catalog.publish(draft,expected_digest=before,
                            protected_reads=tuple((w.observation(),r) for w,r in extra))
            report=dict(accepted=True,old_ref=(ref.space,ref.version),
                        new_ref=(revised.space,revised.version),authority="geometric_candidate_only")
        else:
            runner=discover if operation=="discover" else morph_split
            report=runner(catalog,context,sensor,fit,cal,contrast,protect=protect,
                          policy=policy,protected_reads=tuple((w.observation(),r) for w,r in extra))
        if catalog.digest()!=before:
            candidate=_seal(catalog,n,pins+tuple(staged))
            _open(candidate)
            if self.digest()!=expected_digest:
                raise Refused("stale acquisition owner publication")
            self._blob=candidate
        return {**report,"owner_before":expected_digest,"owner_after":self.digest(),
                "source_pins_added":len(staged) if catalog.digest()!=before else 0,
                "source_qualification":"declared_digest_group_no_authentication"}
