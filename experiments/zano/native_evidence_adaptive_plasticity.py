"""Wave54 adapter: identical optimized fixed comparator, Wave53 early
control, coverage-only ablation and consensus-gated coverage. No changes
to native physics, context routing, credit, edit acceptance or prior waves.
"""
from time import perf_counter_ns
from recurrent_neurogenesis import DemandLedger,GrowthPolicy
from self_organizing_context import LifePolicy
from native_contextual_topological_engrams import BankGrowth
from native_adaptive_connectome_consolidation import ConsolidationSession
from evidence_adaptive_plasticity import EvidencePolicy,CoverageWindow,IndexedConnectomeStore,IndexedMotifConsensus


class EvidenceSession(ConsolidationSession):
    MODES54=("fixed_reference","fixed_indexed","early_fixed","coverage","consensus_coverage")
    def __init__(self,owner,mode="consensus_coverage",life=LifePolicy(slots=3),
                 growth=GrowthPolicy(),block=8,fast=4,fast_max=3,coverage=EvidencePolicy()):
        if mode not in self.MODES54 or type(coverage) is not EvidencePolicy:
            raise ValueError("evidence mode")
        if growth.min_positive>coverage.maximum:raise ValueError("coverage insufficient")
        super().__init__(owner,"consolidated" if mode=="early_fixed" else "factorized",
                         life,growth,block,fast,fast_max)
        self.mode54=mode;self.coverage_policy=coverage
        if mode!="fixed_reference":
            self.store=IndexedConnectomeStore(self.store.base,owner.n_population,life)
            self.consensus=IndexedMotifConsensus()
        self.coverage_windows={}
        self.coverage_resolved=0;self.coverage_timeouts=0;self.coverage_hits=0

    def _transfers(self,d):
        transfers=super()._transfers(d)
        for t in transfers:
            if t.kind in ("archive_evict","archive_expire"):
                self.coverage_windows.pop(t.uid,None)
        return transfers

    def train(self,trial):
        q=super().train(trial)
        q["direct_contact_reads"]=getattr(self.store,"contact_reads",0)
        q["pending_coverage"]=tuple((u,w.receipt()) for u,w in sorted(self.coverage_windows.items()))
        return q

    def _observe(self,uid,sample,pre,post,credit):
        if self.mode54 not in ("coverage","consensus_coverage"):
            return super()._observe(uid,sample,pre,post,credit)
        start=perf_counter_ns()
        b=self.banks.setdefault(uid,BankGrowth(DemandLedger(self.owner.n_population,self.growth)))
        b.count+=1
        window=self.windows.get(uid)
        cur=sample.episode.episode_id
        if window is None:
            b.ledger.observe(cur,pre,post,credit)
            early=(self.mode54=="consensus_coverage" and b.count==self.fast
                   and self.fast_attempts.get(uid,0)<self.fast_max)
            if not early and b.count!=self.standard:
                self.controller_ns+=perf_counter_ns()-start;return None
            rank=b.ledger.rank(*self.graph())
            witnesses=()
            if early:
                candidates=self.consensus.candidates(uid,rank,self.store)
                if not candidates:
                    self.controller_ns+=perf_counter_ns()-start;return None
                b.pending,witnesses=candidates[0];b.donors=tuple(w.uid for w in witnesses)
                self.fast_attempts[uid]=self.fast_attempts.get(uid,0)+1
                self.fast_nominations+=1;span=self.fast
            else:
                candidates=self.donors.candidates(uid,rank)
                b.pending,b.donors=candidates[0] if candidates else (None,())
                span=self.standard
            self.windows[uid]=(span,witnesses);b.ledger.clear()
            if b.pending is not None:
                self.coverage_windows[uid]=CoverageWindow(b.pending.cutoff,self.growth.source_floor,
                                                        self.growth.min_positive,self.coverage_policy)
            self.controller_ns+=perf_counter_ns()-start
            return dict(kind="nominate",uid=uid,ranking=rank,nomination=b.pending,
                        donors=b.donors,graph=self.graph_receipt(),span=span,
                        accelerated=bool(witnesses),consensus=witnesses,coverage_policy=self.coverage_policy)
        span,witnesses=window
        b.later.append(sample)
        cov=self.coverage_windows.get(uid)
        if cov is None:
            # Preserve the fixed cadence for an empty nomination.
            if len(b.later)<span:
                self.controller_ns+=perf_counter_ns()-start;return None
            status="no_candidate"
        else:
            n=b.pending
            status=cov.observe(cur,float(credit[n.target]),float(pre[n.source]))
            if status=="collecting":
                self.controller_ns+=perf_counter_ns()-start;return None
            assert tuple(x.episode_id for x in cov.samples)==tuple(x.episode.episode_id for x in b.later)
            self.coverage_hits+=cov.hits
            self.coverage_resolved+=1
            self.coverage_timeouts+=status=="coverage_timeout"
        current=()
        if witnesses:
            self.fast_validations+=1
            q=self.consensus.candidates(uid,[b.pending],self.store)
            current=q[0][1] if q else ()
        self.controller_ns+=perf_counter_ns()-start
        reason="coverage_timeout" if status=="coverage_timeout" else ("consensus_expired" if witnesses and not current else None)
        if reason is not None:
            self.fast_expired+=reason=="consensus_expired"
            rec=dict(kind="validate",uid=uid,nomination=b.pending,donors=b.donors,
                     ids=tuple(x.episode.episode_id for x in b.later),graph=self.graph_receipt(),
                     edit=None,verdict=None,reason=reason,certificates=(),off=(),on=(),
                     nominal_ticks=0,actual_ticks=0,rollback=False)
        else:
            # Exactly one terminal paired intervention on the complete
            # consecutive tape at current graph weights. No cherry picking.
            rec=self._validate(uid,b)
            if witnesses and rec["verdict"] and rec["verdict"].accepted:self.fast_edits+=1
        rec.update(span=span,accelerated=bool(witnesses),consensus=witnesses,current_consensus=current,
                   coverage=cov.receipt() if cov else None,validation_span=len(b.later))
        b.count=0;b.pending=None;b.donors=();b.later.clear()
        del self.windows[uid];self.coverage_windows.pop(uid,None)
        return rec
