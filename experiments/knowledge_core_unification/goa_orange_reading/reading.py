"""GOA-Orange: read-only local resonances with certified progressive refinement.

This component neither adds pages to HKB nor substitutes for native ZAP. It uses
NativeKnowledgeCore's layout, pair operator, page authority and current activation
unchanged. No network/graph traversal or language prediction is performed.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import weakref

import numpy as np

from ziwago.memory.native_knowledge_core import (
    Activation, HarmonicCode, Layout, NativeKnowledgeCore, Page, PAIRS, ROLES,
    digest, frozen, integer, number,
)


def code_from64(h, layout=Layout()):
    """Strict 64D typed entrance; no implicit normalization or re-encoding."""
    h = frozen(h, (64,))
    return HarmonicCode(layout, tuple(h[s] for s in layout.slices[:3]))


def _f64(a):
    a = np.ascontiguousarray(a, dtype='<f8')
    if not np.isfinite(a).all():
        raise ValueError('finite geometry required')
    return np.frombuffer(a.tobytes(), dtype='<f8').reshape(a.shape)


@dataclass(frozen=True, eq=False)
class LocalPhaseChart:
    """FPE chart: phase increments ΩΔ on independent harmonic planes.

    This is query-local geometry, not an HKB fact or an activation policy.
    Frequencies are Gaussian random features by default, so expected cosine
    kernel is exp(-||Δ||²/2). At finite width, aliasing is still possible.
    """
    layout: Layout
    spectra: tuple[np.ndarray, ...]

    def __post_init__(self):
        if len(self.spectra) != len(ROLES):
            raise ValueError('one spectrum per typed role')
        fs = tuple(_f64(f) for f in self.spectra)
        n = fs[0].shape[1] if fs[0].ndim == 2 else 0
        if n < 1 or any(f.shape != (d//2, n) for f,d in zip(fs,self.layout.roles)):
            raise ValueError('compatible local phase spectra required')
        object.__setattr__(self, 'spectra', fs)

    @classmethod
    def gaussian(cls, layout=Layout(), dimensions=2, seed=1337, bandwidth=1.):
        integer(dimensions, 1); integer(seed)
        if not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError('positive finite bandwidth required')
        rng = np.random.default_rng(seed)
        return cls(layout, tuple(rng.normal(0., 1./bandwidth, (d//2, dimensions))
                                 for d in layout.roles))

    @property
    def dimensions(self):
        return self.spectra[0].shape[1]

    @property
    def logical_bytes(self):
        return sum(f.nbytes for f in self.spectra)

    @property
    def fingerprint(self):
        h = sha256(repr(self.layout).encode())
        for f in self.spectra:
            h.update(f.tobytes())
        return h.hexdigest()

    def orient(self, code, delta, roles=ROLES):
        if code.layout != self.layout:
            raise ValueError('phase chart layout mismatch')
        d = _f64(delta)
        roles = tuple(roles)
        if d.shape != (self.dimensions,) or len(set(roles)) != len(roles) or any(r not in ROLES for r in roles):
            raise ValueError('local shift or role mask')
        if not np.any(d) or not roles:
            return code
        fs = []
        for i, f in enumerate(code.fields):
            if ROLES[i] not in roles:
                fs.append(f); continue
            phi = self.spectra[i] @ d
            if not np.isfinite(phi).all():
                raise ValueError('nonfinite phase increment')
            v = f.reshape(-1, 2).astype(float)
            c,s = np.cos(phi), np.sin(phi)
            out = np.column_stack((v[:,0]*c-v[:,1]*s, v[:,0]*s+v[:,1]*c))
            fs.append(frozen(out.reshape(-1)))
        return HarmonicCode(code.layout,tuple(fs))

    def shift_fingerprint(self, delta, roles):
        d = _f64(delta)
        return sha256((self.fingerprint+repr(tuple(roles))).encode()+d.tobytes()).hexdigest()


@dataclass(frozen=True)
class ReadCounts:
    metadata_pages: int
    metadata_index_pages: int
    eligible_pages: int
    roles_read: int
    interaction_blocks_read: int
    payload_bytes_read: int
    query_interactions: int
    pages_refined: int
    threshold_pruned: int
    rank_pruned: int
    page_authority_reads: int
    source_fingerprint_bytes: int


@dataclass(frozen=True, eq=False)
class LocalResonance:
    page: Page
    page_sha: str
    fields: tuple[float, ...]
    interactions: tuple[float, ...]
    score: float
    zap_weight: float

    @property
    def source(self):
        p = self.page
        return (p.key, p.zone, p.revision, p.event, self.page_sha)

    @property
    def rank(self):
        return self.score*self.zap_weight


@dataclass(frozen=True, eq=False)
class ReadResult:
    origin_sha: str
    oriented_sha: str
    orientation_sha: str | None
    bank_revision: int
    activation_zones: tuple[int,...]
    activation_weights: tuple[float,...]
    zones_read: tuple[int,...]
    active_roles: tuple[int,...]
    threshold: float
    limit: int | None
    hits: tuple[LocalResonance,...]
    counts: ReadCounts
    complete_threshold_set: bool
    complete_local_threshold_set: bool
    certified_global_topk: bool
    # Identity of the read session is an ephemeral capability, not a proof of
    # native physical delivery; it prevents combining unrelated sessions.
    issuer: object
    activation_pin: str | None = None


@dataclass(frozen=True)
class StageProgress:
    new_zones: tuple[int,...]
    covered_zones: tuple[int,...]
    counts: ReadCounts
    certified_global_topk: bool
    complete_threshold_set: bool


@dataclass(frozen=True,eq=False)
class StagedRead:
    receipt: ReadResult
    steps: tuple[StageProgress,...]
    planned_stages: tuple[tuple[int,...],...]
    stopped_early: bool


@dataclass(frozen=True)
class Intersection:
    sources: tuple[tuple, ...]
    complete: bool
    # A missing item in top-k is not a negative factual assertion.
    discarded_are_unknown: bool


def _cos(a,b,a_norm):
    # Same FP32 norm product/division as the stock reader; cache the query
    # norm and use scalar saturation to avoid repeated Numpy dispatch.
    n = float(a_norm*np.linalg.norm(b))
    if n<=1e-12:return 0.
    v=np.dot(a,b)/n
    return -1. if v < -1. else 1. if v > 1. else float(v)


def _ordered(res):
    return (-res[0]*res[1],res[2].key)


def _activation_pin(activation):
    # Pin all authoritative plan fields, not just identical-looking ranks.
    a=activation
    return sha256(repr((a.source,a.revision,a.zones,a.weights,a.energy,a.budget,a.features.shape)).encode()
                  +np.ascontiguousarray(a.features,dtype='<f4').tobytes()).hexdigest()


def _signature(r):
    return (r.origin_sha,r.oriented_sha,r.orientation_sha,r.bank_revision,r.activation_zones,r.activation_weights,
            r.active_roles,r.threshold,r.limit,r.activation_pin)


def _add_counts(*counts):
    return ReadCounts(*(sum(getattr(c,k) for c in counts) for k in ReadCounts.__dataclass_fields__))


def _delta_counts(new,old):
    if old is None:return new
    return ReadCounts(*(getattr(new,k)-getattr(old,k) for k in ReadCounts.__dataclass_fields__))


class LocalReadingSession:
    """HKB owner-local, revision-pinned ephemeral page reference view.

    No duplicate array storage or persistent index. `page_authority_reads`
    counts explicit `bank.pages` calls (one per session), while logical
    payload-block traffic counts exact slices read by the geometric scorer.
    On an in-process bank this is NOT a network I/O measurement. Caller must
    serialize read sessions against HKB writers; native HKB isn't thread-safe.
    """
    def __init__(self, bank: NativeKnowledgeCore):
        if not isinstance(bank, NativeKnowledgeCore):
            raise TypeError('native HKB authority required')
        self.bank = bank
        self.revision = bank.revision
        self._pages = bank.pages  # immutable Page payloads; references only
        self._issuer = object()
        self._issued = weakref.WeakSet()
        buckets = {}
        for p in self._pages:
            buckets.setdefault(p.zone,[]).append(p)
        self._buckets = {z:tuple(ps) for z,ps in buckets.items()}
        self._reads = 0
        self._guard()

    def _guard(self):
        if self.bank.revision != self.revision:
            raise ValueError('stale local reading session')

    def _check(self,code,activation):
        self._guard()
        # Same authoritative source/revision pin as NativeKnowledgeCore.recall.
        if (not isinstance(code,HarmonicCode) or code.layout!=self.bank.layout or
            not isinstance(activation,Activation) or activation.issuer is not self.bank._issuer or
            activation.source != code.fingerprint or activation.revision!=self.revision):
            raise ValueError('foreign or stale activation')
        if (len(activation.zones)!=len(activation.weights) or len(set(activation.zones))!=len(activation.zones)
            or any(type(z) is not int or z<0 or z>=self.bank.zones for z in activation.zones)):
            raise ValueError('invalid activation zones')
        return dict(zip(activation.zones,(number(w) for w in activation.weights)))

    def read(self,code,activation,*,chart=None,delta=None,phase_roles=ROLES,
             active=(0,1,2),limit=2,threshold=.2,progressive=True,zones=None,
             adaptive_order=False):
        return self._read(code,activation,chart=chart,delta=delta,phase_roles=phase_roles,active=active,
                          limit=limit,threshold=threshold,progressive=progressive,zones=zones,adaptive_order=adaptive_order)

    def _read(self,code,activation,*,chart=None,delta=None,phase_roles=ROLES,
              active=(0,1,2),limit=2,threshold=.2,progressive=True,zones=None,
              adaptive_order=False,previous=None,work=None):
        """Dense-or-certified progressive read on exactly the same geometry.

        Top-k ranking is stock score*ZAP weight, with stock page-key tie break.
        A page with m unscored blocks is bounded by (known_sum + m)/total;
        because every cosine is clipped to [-1,1], pruning is exact. A few
        FP64 ulps are added conservatively to avoid tie-bound roundoff.
        """
        weights = self._check(code,activation)
        threshold=number(threshold,-1,1)
        selection=tuple(activation.zones) if zones is None else tuple(zones)
        if len(set(selection))!=len(selection) or any(type(z) is not int or z not in weights for z in selection):
            raise ValueError('local zones must be an authoritative ZAP subset')
        # Preserve native activation order, regardless of caller iteration.
        selection=tuple(z for z in activation.zones if z in selection)
        if limit is not None: integer(limit,1)
        active=tuple(active)
        if not active or len(set(active))!=len(active) or any(type(i) is not int or i not in (0,1,2) for i in active):
            raise ValueError('nonempty typed role mask')
        phase_roles=tuple(phase_roles)
        if chart is None:
            if delta is not None: raise ValueError('missing phase chart')
            oriented=code;shift_sha=None
        else:
            if not isinstance(chart,LocalPhaseChart) or delta is None: raise ValueError('phase chart and shift required')
            oriented=chart.orient(code,delta,phase_roles);shift_sha=chart.shift_fingerprint(delta,phase_roles)
        pin=_activation_pin(activation)
        sig=(code.fingerprint,oriented.fingerprint,shift_sha,self.revision,tuple(activation.zones),tuple(activation.weights),active,threshold,limit,pin)
        seen=set();old_hits={}
        if previous is not None:
            if not isinstance(previous,ReadResult) or previous not in self._issued or previous.issuer is not self._issuer or _signature(previous)!=sig:
                raise ValueError('incumbent requires same issued source, geometry and activation')
            seen=set(previous.zones_read)
            if seen.intersection(selection):raise ValueError('staged reads must be disjoint')
            old_hits={h.page.key:h for h in previous.hits}
        union=tuple(z for z in activation.zones if z in seen or z in selection)
        pairs=tuple(k for k,(i,j) in enumerate(PAIRS) if i in active and j in active)
        total=len(active)+len(pairs)
        slices=self.bank.layout.slices
        # Query interactions are lazily calculated by the original operator.
        # A single internal staged call reuses lazy query interactions; an
        # externally continued receipt does not smuggle operator state.
        if work is not None:
            if not work:
                work.update(signature=sig,qpair={},qnorm={},role_norm={i:np.linalg.norm(oriented.fields[i]) for i in active})
            elif work['signature']!=sig:raise ValueError('changed internal staged query')
            qpair=work['qpair'];qnorm=work['qnorm'];role_norm=work['role_norm']
        else:
            qpair={};qnorm={};role_norm={i:np.linalg.norm(oriented.fields[i]) for i in active}
        initial_pairs=len(qpair);eligible=[]
        rread=iread=bytes_read=refined=pth=prank=0
        admitted=[(h.score,h.zap_weight,h.page,h.fields,h.interactions) for h in old_hits.values()]
        admitted.sort(key=_ordered)
        truncated=previous is not None and not previous.complete_local_threshold_set

        def role_scores(p):
            nonlocal rread,bytes_read
            fs=[0.]*3
            for i in active:
                b=p.payload[slices[i]];fs[i]=_cos(oriented.fields[i],b,role_norm[i])
                rread+=1;bytes_read+=b.nbytes
            return tuple(fs)

        def pair_score(p,k):
            nonlocal iread,bytes_read
            if k not in qpair:
                i,j=PAIRS[k]
                qpair[k]=self.bank.operator.pair(oriented.fields[i],oriented.fields[j],k)
                qnorm[k]=np.linalg.norm(qpair[k])
            b=p.payload[slices[k+3]]
            iread+=1;bytes_read+=b.nbytes
            return _cos(qpair[k],b,qnorm[k])

        def bound(fs,ps,remaining):
            # Native sum order: roles then each pair. A positive roundoff
            # allowance (roughly 16 ulps at unity) is safe for <=6 terms.
            return (sum(fs[i] for i in active)+sum(ps[k] for k in pairs)+remaining)/total+4e-15

        def prunable(u,w,p):
            nonlocal pth,prank,truncated
            if u < threshold:
                pth+=1;return True
            if limit is not None and len(admitted)>=limit:
                worst=admitted[-1]
                if u*w < worst[0]*worst[1]:
                    prank+=1;truncated=True;return True
            return False

        metadata=0
        for z in selection:
            ps=self._buckets.get(z,());metadata+=len(ps)
            # A zone's score*weight is bounded by its authoritative weight.
            # A carried exact kth winner can reject an entire dominated zone
            # before reading even a canonical role. Equal bounds never prune.
            if progressive and ps and limit is not None and len(admitted)>=limit and weights[z] < admitted[-1][0]*admitted[-1][1]:
                prank+=len(ps);truncated=True;continue
            for p in ps:
                fs=role_scores(p)
                u=bound(fs,(0.,0.,0.),len(pairs))
                eligible.append((u*weights[p.zone],p,fs,u))
        if progressive:
            eligible.sort(key=lambda t:(-t[0],t[1].key))
        for _,p,fs,u in eligible:
            w=weights[p.zone];ps=[0.]*3
            if progressive and prunable(u,w,p):continue
            if pairs: refined+=1
            # Predicted interaction cosine is the product of observed role
            # similarities; it is ONLY an ordering heuristic. The certified
            # bound never relies on this approximation or CountSketch parity.
            order=(sorted(pairs,key=lambda k: (-(1.-fs[PAIRS[k][0]]*fs[PAIRS[k][1]])/
                                                    (slices[k+3].stop-slices[k+3].start),k))
                   if progressive and adaptive_order else pairs)
            for q,k in enumerate(order):
                ps[k]=pair_score(p,k)
                if progressive and q+1<len(pairs) and prunable(bound(fs,ps,len(pairs)-q-1),w,p):break
            else:
                score=sum([fs[i] for i in active]+[ps[k] for k in pairs])/total
                if score<threshold:continue
                admitted.append((score,w,p,fs,tuple(ps)))
                if limit is not None:
                    admitted.sort(key=_ordered)
                    if len(admitted)>limit:
                        admitted.pop();truncated=True
        if limit is None:
            admitted.sort(key=_ordered)
        # Only emitted hits pay full-payload source digest traffic. Report
        # these bytes separately so sparse scoring cannot hide receipt cost.
        output=[];receipt_bytes=0
        for score,w,p,fs,ps in admitted:
            if p.key in old_hits:
                h=old_hits[p.key]
                if h.page is not p:raise RuntimeError('incumbent page identity changed')
            else:
                h=LocalResonance(p,p.fingerprint,fs,ps,score,w);receipt_bytes+=p.payload.nbytes
            output.append(h)
        hits=tuple(output)
        self._guard()
        first=self._reads==0
        counts=ReadCounts(metadata,len(self._pages) if first else 0,metadata,rread,iread,bytes_read,len(qpair)-initial_pairs,refined,pth,prank,
                          int(first),receipt_bytes)
        if previous is not None:counts=_add_counts(previous.counts,counts)
        self._reads+=1
        covered=set(union)==set(activation.zones)
        certified=covered or self._unseen_certificate(union,tuple(activation.zones),tuple(activation.weights),hits,limit)
        r=ReadResult(code.fingerprint,oriented.fingerprint,shift_sha,self.revision,tuple(activation.zones),
                          tuple(activation.weights),union,active,threshold,limit,hits,counts,covered and not truncated,not truncated,certified,self._issuer,pin)
        self._issued.add(r)
        return r

    def continue_zones(self,previous,code,activation,*,zones,chart=None,delta=None,
                       phase_roles=ROLES,progressive=True,adaptive_order=False):
        """Continue a live qualified cumulative receipt in only new zones.

        Externally supplied incumbents pay one explicit source qualification.
        Their role mask, threshold and k are inherited, never silently changed.
        The new read must use exactly the same query/phase chart and actual ZAP
        activation pin. This is safe even if a partial receipt had no global
        certificate: its incumbents are exact among already visited zones.
        """
        self.qualify_result(previous,activation=activation)
        return self._read(code,activation,chart=chart,delta=delta,phase_roles=phase_roles,
                          active=previous.active_roles,limit=previous.limit,threshold=previous.threshold,
                          progressive=progressive,zones=zones,adaptive_order=adaptive_order,previous=previous)

    def read_staged(self,code,activation,*,stages,chart=None,delta=None,phase_roles=ROLES,
                    active=(0,1,2),limit=2,threshold=.2,progressive=True,adaptive_order=False,
                    stop_early=True,max_stages=None):
        """Ordered bounded zone reads carrying one exact incumbent and query cache.

        Internal steps share a pinned session and read-side operator workspace;
        no repeated source-authority enumerations. Qualify the final receipt
        at the consumer, as for any local read. Global early stop requires the
        strict unseen-zone certificate; an uncertified partial receipt still
        reports the exact top-k *of visited zones only*.
        """
        weights=self._check(code,activation);active=tuple(active);phase_roles=tuple(phase_roles)
        if type(stop_early) is not bool:raise ValueError('stop_early flag')
        if max_stages is not None:integer(max_stages,1)
        plan=tuple(tuple(group) for group in stages);seen=set()
        for group in plan:
            if not group or len(set(group))!=len(group) or any(type(z) is not int or z not in weights for z in group) or seen.intersection(group):
                raise ValueError('nonempty disjoint authoritative zone stages')
            seen.update(group)
        budgeted=plan if max_stages is None else plan[:max_stages]
        previous=None;steps=[];work={}
        for group in budgeted:
            r=self._read(code,activation,chart=chart,delta=delta,phase_roles=phase_roles,active=active,limit=limit,
                         threshold=threshold,progressive=progressive,zones=group,adaptive_order=adaptive_order,previous=previous,work=work)
            steps.append(StageProgress(tuple(z for z in activation.zones if z in group),r.zones_read,
                                       _delta_counts(r.counts,previous.counts if previous is not None else None),
                                       r.certified_global_topk,r.complete_threshold_set))
            previous=r
            if stop_early and r.certified_global_topk:break
        if previous is None:
            previous=self._read(code,activation,chart=chart,delta=delta,phase_roles=phase_roles,active=active,limit=limit,
                                threshold=threshold,progressive=progressive,zones=(),adaptive_order=adaptive_order)
        return StagedRead(previous,tuple(steps),plan,len(steps)<len(budgeted) and previous.certified_global_topk)

    @staticmethod
    def _unseen_certificate(selection,all_zones,weights,hits,limit):
        # Any unvisited page has score<=1. Strict inequality is necessary
        # because unseen pages may tie and own a lexicographically earlier key.
        unseen=[w for z,w in zip(all_zones,weights) if z not in selection]
        return bool(limit is not None and len(hits)>=limit and unseen and min(h.rank for h in hits)>max(unseen))

    def merge_zones(self,*results):
        """Merge staged source-exact reads without constructing a new ZAP.

        Local top-k is sufficient for the global top-k over covered zones.
        Uncovered zones are explicitly reported; global certification requires
        full coverage or the safe unseen-zone bound above.
        """
        self._guard()
        if not results or any(not isinstance(r,ReadResult) or r not in self._issued for r in results):
            raise ValueError('current issued results required')
        r0=results[0];sig=_signature(r0)
        if any(_signature(r)!=sig for r in results):
            raise ValueError('only identical query geometry/activation can be staged')
        seen=set();hs={}
        for r in results:
            if seen.intersection(r.zones_read):
                raise ValueError('staged reads must be disjoint; overlap counted twice')
            seen.update(r.zones_read)
            for h in r.hits:hs[h.source]=h
        zones=tuple(z for z in r0.activation_zones if z in seen)
        hits=tuple(sorted(hs.values(),key=lambda h:(-h.rank,h.page.key)))
        total=len(hits)
        if r0.limit is not None:hits=hits[:r0.limit]
        covered=set(zones)==set(r0.activation_zones)
        certified=covered or self._unseen_certificate(zones,r0.activation_zones,r0.activation_weights,hits,r0.limit)
        local_complete=len(hits)==total and all(r.complete_local_threshold_set for r in results)
        complete=covered and local_complete
        # For truncated per-zone reads, conservatively all omitted pages are
        # unknown even if global top-k is exactly certified.
        counts=_add_counts(*(r.counts for r in results))
        r=ReadResult(r0.origin_sha,r0.oriented_sha,r0.orientation_sha,self.revision,r0.activation_zones,r0.activation_weights,
                     zones,r0.active_roles,r0.threshold,r0.limit,hits,counts,complete,local_complete,certified,self._issuer,r0.activation_pin)
        self._issued.add(r)
        return r

    def qualify_result(self,result,*,activation=None):
        """Public consumer-boundary check, optionally pinning the actual plan."""
        return self.qualify_results(result,activation=activation)[0]

    def qualify_results(self,*results,activation=None):
        """Atomically qualify same-session receipts from multiple typed reads.

        Exactly one *additional* authoritative `bank.pages` enumeration for
        the whole batch, outside scoring `ReadCounts`. Validate the whole
        immutable page census (including non-winners), and hash each distinct
        emitted page once. Issuance/revision/identity and all result metadata
        are checked; stale or foreign members refuse the entire batch. This
        remains read-only geometry, never a native physical Event receipt.
        """
        self._guard()
        if not results or any(not isinstance(r,ReadResult) or r not in self._issued
                              or r.issuer is not self._issuer or r.bank_revision!=self.revision for r in results):
            raise ValueError('foreign or altered local read receipt batch')
        if activation is not None:
            if (not isinstance(activation,Activation) or activation.issuer is not self.bank._issuer
                or activation.revision!=self.revision):
                raise ValueError('foreign or stale consumer activation')
            pin=_activation_pin(activation)
            if any(r.origin_sha!=activation.source or r.activation_pin!=pin for r in results):
                raise ValueError('consumer activation differs from issued read')
        live=self.bank.pages
        if len(live)!=len(self._pages) or any(a is not b for a,b in zip(live,self._pages)):
            raise ValueError('live HKB page census changed outside the session')
        current={p.key:p for p in live}
        fingerprints={}
        for result in results:
            for h in result.hits:
                p=current.get(h.page.key)
                if p is not h.page:
                    raise ValueError('stale or changed HKB page source')
                if p.key not in fingerprints:
                    fingerprints[p.key]=p.fingerprint
                if (p.key,p.zone,p.revision,p.event,fingerprints[p.key])!=h.source:
                    raise ValueError('stale or changed HKB page source')
        self._guard()
        return results

    def intersection(self,*results):
        """Geometric conjunction over current, source-exact returned pages.

        Not a graph search, nor proof that unreturned pages fail a logical
        fact. For exhaustive threshold reads, intersection is complete.
        """
        self._guard()
        if len(results)<2 or any(not isinstance(r,ReadResult) or r not in self._issued or r.issuer is not self._issuer or
            r.bank_revision!=self.revision for r in results):
            raise ValueError('current same-session local results required')
        sources=set(h.source for h in results[0].hits)
        for r in results[1:]: sources.intersection_update(h.source for h in r.hits)
        complete=all(r.complete_threshold_set for r in results)
        return Intersection(tuple(sorted(sources)),complete,not complete)
