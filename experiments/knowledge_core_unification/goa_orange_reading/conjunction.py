"""R05: source-current exact geometric conjunction, not logical fact inference.

Read an exact threshold set first, then score only its surviving source pages
under each additional, independently authorized C/ZAP clause. No graph
traversal, native execution permission or standalone top-k receipt is forged.
"""
from __future__ import annotations
from dataclasses import dataclass
import weakref
import numpy as np
from .reading import (LocalReadingSession, LocalPhaseChart, LocalResonance,
                      ReadResult, ReadCounts, _activation_pin, _cos, _add_counts)
from ziwago.memory.native_knowledge_core import ROLES, PAIRS, integer, number


@dataclass(frozen=True,eq=False)
class ReadClause:
    code: object
    activation: object
    active: tuple[int,...]=(0,1,2)
    threshold: float=.2
    limit: int|None=None
    zones: tuple[int,...]|None=None
    chart: LocalPhaseChart|None=None
    delta: tuple[float,...]|None=None
    phase_roles: tuple[str,...]=ROLES

    def __post_init__(self):
        object.__setattr__(self,'active',tuple(self.active));object.__setattr__(self,'phase_roles',tuple(self.phase_roles))
        if self.zones is not None:object.__setattr__(self,'zones',tuple(self.zones))
        if self.delta is not None:object.__setattr__(self,'delta',tuple(self.delta))


@dataclass(frozen=True)
class ClauseStamp:
    origin_sha: str
    oriented_sha: str
    orientation_sha: str|None
    activation_pin: str
    activation_zones: tuple[int,...]
    activation_weights: tuple[float,...]
    selected_zones: tuple[int,...]
    active_roles: tuple[int,...]
    threshold: float
    limit: int|None


@dataclass(frozen=True,eq=False)
class ConjunctiveHit:
    evidence: tuple[LocalResonance,...]

    @property
    def source(self):return self.evidence[0].source


@dataclass(frozen=True)
class ClauseProgress:
    stamp: ClauseStamp
    zones_read: tuple[int,...]
    candidates_in: int
    candidates_out: int
    truncated: bool
    prefix_complete: bool
    skipped_empty: bool
    counts: ReadCounts


@dataclass(frozen=True,eq=False)
class ConjunctionResult:
    stamps: tuple[ClauseStamp,...]
    progress: tuple[ClauseProgress,...]
    candidates: tuple[ConjunctiveHit,...]
    all_clauses_resolved: bool
    complete: bool
    empty_certificate: bool
    counts: ReadCounts
    initial_receipt: ReadResult
    bank_revision: int
    issuer: object

    @property
    def confirmed_sources(self):
        """Positive exact survivors only after every requested clause resolved.

        Complete=False means absence is unknown, even when some positives are
        confirmed. A partially processed candidate is not a conjunction hit.
        """
        return tuple(h.source for h in self.candidates) if self.all_clauses_resolved else ()


@dataclass(frozen=True,eq=False)
class _Prepared:
    stamp: ClauseStamp
    oriented: object
    weights: dict


def _zero_counts():return ReadCounts(*(0 for _ in ReadCounts.__dataclass_fields__))


class ConjunctiveSession(LocalReadingSession):
    """Optional repeated read over the exact source identities of prior C hits.

    A clause is a geometric threshold query under its own C input and current
    native ZAP activation. A conjunction is set intersection of those returned
    source identities, not an assertion that the facts are semantically true.
    """
    def __init__(self, bank):
        super().__init__(bank)
        self._conjunctions=weakref.WeakSet()

    def _prepare_clause(self,clause):
        if not isinstance(clause,ReadClause):raise TypeError('typed read clause required')
        c,a=clause.code,clause.activation;weights=self._check(c,a)
        active=clause.active
        if not active or len(set(active))!=len(active) or any(type(i) is not int or i not in (0,1,2) for i in active):
            raise ValueError('nonempty typed role mask')
        threshold=number(clause.threshold,-1,1);limit=clause.limit
        if limit is not None:integer(limit,1)
        z=tuple(a.zones) if clause.zones is None else clause.zones
        if len(set(z))!=len(z) or any(type(i) is not int or i not in weights for i in z):raise ValueError('clause zones must be an authoritative ZAP subset')
        z=tuple(i for i in a.zones if i in z)
        if clause.chart is None:
            if clause.delta is not None:raise ValueError('missing phase chart')
            oriented=c;shift=None
        else:
            if not isinstance(clause.chart,LocalPhaseChart) or clause.delta is None:raise ValueError('chart and shift required')
            oriented=clause.chart.orient(c,clause.delta,clause.phase_roles);shift=clause.chart.shift_fingerprint(clause.delta,clause.phase_roles)
        stamp=ClauseStamp(c.fingerprint,oriented.fingerprint,shift,_activation_pin(a),tuple(a.zones),tuple(a.weights),z,active,threshold,limit)
        return _Prepared(stamp,oriented,weights)

    def _restricted(self,prepared,candidates,*,progressive=True):
        """Exactly score only the source-exact prior candidates.

        Returns restricted evidence rather than a ReadResult, since global
        top-k over an individual clause's entire HKB is deliberately unknown.
        """
        stamp=prepared.stamp;q=prepared.oriented;active=stamp.active_roles;threshold=stamp.threshold
        if stamp.limit is not None:raise ValueError('restricted clause cannot substitute for global top-k')
        pairs=tuple(k for k,(i,j) in enumerate(PAIRS) if i in active and j in active);total=len(active)+len(pairs)
        slices=self.bank.layout.slices;qnorm={i:np.linalg.norm(q.fields[i]) for i in active};pair_q={};pair_norm={}
        eligible=rread=iread=bytes_read=refined=pth=0;out=[]
        for hit in candidates:
            # This Page and hash came from an issued current prefix receipt;
            # no source promotion, duplicate HKB page or new hash authority.
            previous=hit.evidence[0];page=previous.page
            if page.zone not in stamp.selected_zones:continue
            eligible+=1;fs=[0.]*3;ps=[0.]*3
            for i in active:
                x=page.payload[slices[i]];fs[i]=_cos(q.fields[i],x,qnorm[i]);rread+=1;bytes_read+=x.nbytes
            known=sum(fs[i] for i in active)
            if progressive and (known+len(pairs))/total+4e-15<threshold:
                pth+=1;continue
            if pairs:refined+=1
            for j,k in enumerate(pairs):
                if k not in pair_q:
                    a,b=PAIRS[k];pair_q[k]=self.bank.operator.pair(q.fields[a],q.fields[b],k);pair_norm[k]=np.linalg.norm(pair_q[k])
                x=page.payload[slices[k+3]];ps[k]=_cos(pair_q[k],x,pair_norm[k]);iread+=1;bytes_read+=x.nbytes
                if progressive and j+1<len(pairs) and (known+sum(ps[v] for v in pairs)+len(pairs)-j-1)/total+4e-15<threshold:
                    pth+=1;break
            else:
                score=sum([fs[i] for i in active]+[ps[k] for k in pairs])/total
                if score<threshold:continue
                h=LocalResonance(page,previous.page_sha,tuple(fs),tuple(ps),score,prepared.weights[page.zone])
                out.append(ConjunctiveHit(hit.evidence+(h,)))
        out=tuple(sorted(out,key=lambda h:h.source))
        counts=ReadCounts(len(candidates),0,eligible,rread,iread,bytes_read,len(pair_q),refined,pth,0,0,0)
        self._guard();return out,counts,False

    def read_conjunction(self,clauses,*,initial=None,max_clauses=None,progressive=True):
        """Validate all clauses, then resolve only current prefix candidates.

        For an externally provided first receipt, qualify its live authority
        and require exact matching first clause geometry/activation. A finite
        or partial first result may contribute confirmed positives but never
        a complete intersection. An exhaustive empty prefix can short-circuit
        later payload reads after every planned clause is validated. Explicit
        clause/budget truncation cannot be disguised as an empty certificate.
        """
        self._guard();clauses=tuple(clauses)
        if len(clauses)<2:raise ValueError('at least two read clauses required')
        if type(progressive) is not bool:raise ValueError('progressive flag')
        if max_clauses is not None:integer(max_clauses,1)
        prepared=tuple(self._prepare_clause(c) for c in clauses)
        stamps=tuple(p.stamp for p in prepared);first=clauses[0];stamp=stamps[0]
        if initial is None:
            initial=self.read(first.code,first.activation,active=first.active,threshold=first.threshold,limit=first.limit,
                              zones=first.zones,chart=first.chart,delta=first.delta,phase_roles=first.phase_roles,progressive=progressive)
        else:
            self.qualify_result(initial,activation=first.activation)
            if (initial.origin_sha!=stamp.origin_sha or initial.oriented_sha!=stamp.oriented_sha or initial.orientation_sha!=stamp.orientation_sha
                or initial.activation_pin!=stamp.activation_pin or initial.active_roles!=stamp.active_roles or initial.threshold!=stamp.threshold
                or initial.limit!=stamp.limit or not set(initial.zones_read)<=set(stamp.selected_zones)):
                raise ValueError('prior result is not the first clause geometry/coverage')
        candidates=tuple(sorted((ConjunctiveHit((h,)) for h in initial.hits),key=lambda h:h.source))
        prefix=initial.complete_threshold_set and set(initial.zones_read)==set(stamp.activation_zones)
        progress=[ClauseProgress(stamp,initial.zones_read,initial.counts.metadata_pages,len(candidates),not initial.complete_local_threshold_set,prefix,False,initial.counts)]
        budget=min(len(clauses),max_clauses) if max_clauses is not None else len(clauses)
        for idx,pr in enumerate(prepared[1:budget],start=1):
            before=len(candidates);empty=not candidates
            if empty:
                counts=_zero_counts()
                # A finite skipped clause might itself have truncated its
                # top-k. Conservatively never assert complete threshold AND.
                truncated=pr.stamp.limit is not None
            elif pr.stamp.limit is not None:
                # A clause with a finite global k cannot be replaced by top-k
                # among the prior intersection: omitted nonprior pages may
                # outrank its survivors. Perform the actual full scoped read,
                # retain only exact matching sources, and report truncation.
                c=clauses[idx]
                exact=self.read(c.code,c.activation,active=c.active,threshold=c.threshold,limit=c.limit,
                                zones=c.zones,chart=c.chart,delta=c.delta,phase_roles=c.phase_roles,progressive=progressive)
                lookup={h.source:h for h in exact.hits}
                candidates=tuple(ConjunctiveHit(h.evidence+(lookup[h.source],)) for h in candidates if h.source in lookup)
                counts=exact.counts;truncated=not exact.complete_local_threshold_set
            else:
                candidates,counts,truncated=self._restricted(pr,candidates,progressive=progressive)
            prefix=prefix and not truncated and set(pr.stamp.selected_zones)==set(pr.stamp.activation_zones)
            # For a validated empty short-circuit, no actual payload zone was
            # read; the stamp still records the authorized intended selection.
            progress.append(ClauseProgress(pr.stamp,() if empty else pr.stamp.selected_zones,before,len(candidates),truncated,prefix,empty,counts))
        resolved=len(progress)==len(clauses);complete=resolved and prefix
        result=ConjunctionResult(stamps,tuple(progress),candidates,resolved,complete,complete and not candidates and any(p.skipped_empty for p in progress),
                                 _add_counts(*(p.counts for p in progress)),initial,self.revision,self._issuer)
        self._guard();self._conjunctions.add(result);return result

    def qualify_conjunction(self,result,*,clauses=None):
        """One current authoritative census; verify only emitted source hashes.

        All evidence shares a source identity within each candidate; each
        separately stamped clause remains visible. Revalidate actual clauses
        when supplied by the consumer. No standalone role/address/physical
        authority is derived from this restricted conjunction result.
        """
        self._guard()
        if (not isinstance(result,ConjunctionResult) or result not in self._conjunctions or result.issuer is not self._issuer
            or result.bank_revision!=self.revision or result.initial_receipt not in self._issued):
            raise ValueError('foreign or stale conjunction result')
        if clauses is not None:
            actual=tuple(self._prepare_clause(c).stamp for c in clauses)
            if actual!=result.stamps:raise ValueError('consumer clauses differ from the issued conjunction')
        live=self.bank.pages
        if len(live)!=len(self._pages) or any(a is not b for a,b in zip(live,self._pages)):
            raise ValueError('live HKB page census changed outside the session')
        current={p.key:p for p in live}
        for hit in result.candidates:
            p=current.get(hit.evidence[0].page.key)
            if p is not hit.evidence[0].page:raise ValueError('changed conjunction page')
            sha=p.fingerprint;source=(p.key,p.zone,p.revision,p.event,sha)
            if len(hit.evidence)!=len(result.progress) or any(h.page is not p or h.source!=source for h in hit.evidence):
                raise ValueError('changed conjunction evidence source')
        self._guard();return result
