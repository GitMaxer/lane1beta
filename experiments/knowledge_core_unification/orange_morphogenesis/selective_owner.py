"""M06 candidate: batch-local geometry qualification after source revisions.

The existing Experience Owner remains the sole A/B state. This wrapper adds
only a conservative dependency manifest: each acquired chart depends on all
sources in its acquisition batch (including contrast/protection/noise) and on
every previously active chart that could have affected novelty admission.
A later batch may become stale while a previous independently qualified
chart remains usable. Stale charts are NEVER removed to create a new winner.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import zlib

from ..hkb.alternatives import VERSION as ALTERNATIVES,_parse
from ..hkb.contract import Query,decode,encode,require
from ..hkb.body import _receipt
from ..hkb.joint import joint_read
from ..hkb.superposition import Memory
from ..global_merge.unified_read import read as unified_read
from .correlated_trajectory import read as correlated_read
from .experience_owner import Owner,_open,Read
from ..hmce.vsa2_projector.semantic_atlas import Ref,_sha

LIMIT=64<<20


def _ref(x):return x.space,x.version

def _all(catalog):
    charts=json.loads(catalog.snapshot())["payload"]["charts"]
    return {(r["ref"]["space"],r["ref"]["version"]) for r in charts}


@dataclass(frozen=True)
class Batch:
    refs: tuple
    sources: tuple
    prior_active: tuple


def _data(inner,batches):
    return dict(version="orange.selective-owner.v1",inner=inner.hex(),
                batches=[(b.refs,b.sources,b.prior_active) for b in batches])


def _seal(inner,batches):
    raw=encode(_data(inner,batches));require(len(raw)<=LIMIT,"manifest budget")
    return b"SQ01"+sha256(raw).digest()+zlib.compress(raw,1)


def _unseal(data):
    require(type(data) is bytes and 36<len(data)<=LIMIT+65536 and data[:4]==b"SQ01",
            "bounded selective archive")
    try:
        d=zlib.decompressobj();raw=d.decompress(data[36:],LIMIT+1)
    except zlib.error as exc:raise ValueError("invalid selective compression") from exc
    require(d.eof and not d.unused_data and not d.unconsumed_tail
            and len(raw)<=LIMIT and sha256(raw).digest()==data[4:36],"selective digest")
    obj=decode(raw,LIMIT);require(obj["version"]=="orange.selective-owner.v1","version")
    inner=bytes.fromhex(obj["inner"])
    bts=tuple(Batch(tuple(map(tuple,r)),tuple(s),tuple(map(tuple,p)))
              for r,s,p in obj["batches"])
    loc,sensor,body,a,pins,width,seed=_open(inner);catalog=a.view()
    known=set();sources=set();active=set()
    group_by_source={p[3]:_sha(p[2]) for p,_ in pins}
    for b in bts:
        require(bool(b.refs) and bool(b.sources) and len(set(b.refs))==len(b.refs)
                and len(set(b.sources))==len(b.sources) and not known.intersection(b.refs)
                and not sources.intersection(b.sources) and set(b.prior_active)==active
                and set(b.sources)<=group_by_source.keys(),
                "invalid acquisition batch partition")
        allowed={group_by_source[s] for s in b.sources}
        retired=set()
        for ref in b.refs:
            chart=catalog.chart(Ref(*ref))
            require(set(chart.groups)<=allowed,"chart/source group mismatch")
            if chart.predecessor is not None:
                parent=_ref(chart.predecessor)
                require(parent in active or parent in b.refs,"missing chart predecessor")
                retired.add(parent)
        active=(active | set(b.refs))-retired
        known.update(b.refs);sources.update(b.sources)
    require(active=={_ref(r) for r in catalog.active()} and known==_all(catalog) and sources=={p[3] for p,_ in pins},
            "manifest omits chart/source")
    require(raw==encode(_data(inner,bts)),"noncanonical selective owner")
    return inner,bts,loc,body,pins,catalog,width,seed


def _invalid(body,pins,batches):
    stale={p[3] for p,_ in pins if p[0] not in body._active
           or _receipt(body._active[p[0]][0])!=p}
    denied=set()
    for batch in batches:
        if stale.intersection(batch.sources) or denied.intersection(batch.prior_active):
            denied.update(batch.refs)
    return denied


class SelectiveOwner:
    """Conservative batch lineage; no chart relearning or runtime activation."""
    def __init__(self,owner):
        require(type(owner) is Owner,"exact experience owner")
        inner=owner.snapshot()
        _,_,_,a,pins,_,_=_open(inner)
        refs=tuple(sorted(_all(a.view())))
        # Migration of an earlier M04/M05 owner conservatively groups all
        # prior acquisition sources into one batch; no false local grant.
        batches=(Batch(refs,tuple(sorted(p[3] for p,_ in pins)),()),) if refs else ()
        self._blob=_seal(inner,batches);_unseal(self._blob)

    def digest(self):return sha256(self._blob).hexdigest()
    def snapshot(self):return self._blob

    @classmethod
    def restore(cls,blob):
        inner,*_=_unseal(blob)
        obj=cls(Owner.restore(inner));obj._blob=blob
        return obj

    def _draft(self,expected):
        require(self.digest()==expected,"stale selective owner")
        return _unseal(self._blob)

    def _publish(self,expected,inner,batches):
        data=_seal(inner,batches);_unseal(data)
        require(self.digest()==expected,"stale selective publication")
        self._blob=data

    def acquire(self,fit,cal,contrast,*,expected_digest,**kwargs):
        inner,bs,loc,b,pins,prior,width,seed=self._draft(expected_digest)
        draft=Owner.restore(inner)
        r=draft.acquire(fit,cal,contrast,expected_digest=draft.digest(),**kwargs)
        _,_,_,next_a,next_pins,_,_=_open(draft.snapshot())
        next_cat=next_a.view()
        if r["geometry_changed"]:
            born=tuple(sorted(_all(next_cat)-_all(prior)))
            novel=tuple(sorted({p[3] for p,_ in next_pins}-{p[3] for p,_ in pins}))
            require(bool(born) and bool(novel),"unqualified geometry mutation")
            bs=bs+(Batch(born,novel,tuple(sorted(_ref(x) for x in prior.active()))),)
        self._publish(expected_digest,draft.snapshot(),bs)
        return r | {"selective_owner":self.digest()}

    def observe(self,packet,*,expected_digest,expected_prior=None):
        inner,bs,*_=self._draft(expected_digest)
        draft=Owner.restore(inner)
        result=draft.observe(packet,expected_prior=expected_prior,expected_digest=draft.digest())
        self._publish(expected_digest,draft.snapshot(),bs);return result

    def revoke(self,receipt,*,expected_digest):
        inner,bs,*_=self._draft(expected_digest)
        draft=Owner.restore(inner)
        result=draft.revoke(receipt,expected_digest=draft.digest())
        self._publish(expected_digest,draft.snapshot(),bs);return result

    def invalid_charts(self):
        _,bs,_,b,pins,c,_,_=_unseal(self._blob)
        return tuple(sorted(_invalid(b,pins,bs)))

    def read(self,program,packet,view64,path):
        expected=self.digest()
        _,bs,loc,b,pins,catalog,width,seed=_unseal(self._blob)
        alt=decode(packet).get("version")==ALTERNATIVES
        choices=_parse(packet) if alt else None
        q=Query.parse(choices[min(choices)][2] if alt else packet)
        facts=joint_read(b,packet)
        status="outside_geometry_scope";result=None
        if (q.scope,q.context,q.time)==loc:
            denied=_invalid(b,pins,bs)
            # Do NOT remove a stale chart from competition: that could elevate
            # a different geometry to a false current winner. Route the intact
            # archived catalog, then refuse all potentially stale competitors.
            route=catalog.route(view64,loc[1],budget=4)
            incomplete=route.total_in_support is None or route.total_in_support>len(route.candidates)
            touched=any(_ref(x.chart) in denied for x in route.candidates)
            if denied and (incomplete or touched or route.status!="routed"):
                status="stale_geometry"
            else:
                m=Memory.acquire(b,tuple(sorted(b.roles)),width=width,seed=seed)
                runner=correlated_read if alt else unified_read
                f=runner(m,program,packet,catalog,view64,path)
                status=f.status;result=f.wire()
        require(self.digest()==expected,"owner changed during selective read")
        return Read(expected,status,facts.wire(),result)
