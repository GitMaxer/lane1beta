"""Wave51 guarded native structural intervention with exact zero screening,
predictive opportunity ranking and bounded retention probes. Original native
integrate/learn and Wave50 generation-safe installation remain unchanged.
"""
from time import perf_counter_ns
import numpy as np
import torch

from native_recurrent_neurogenesis import GrowthSession,digest,replay
from recurrent_neurogenesis import GrowthPolicy,make_edit,install,assess
from predictive_structural_intelligence import (PredictivePolicy,CausalCone,
    ValuePredictor,RetentionArchive,retention_veto,sensory_key)


class PredictiveSession(GrowthSession):
    MODES=("screen","auction","protected")
    def __init__(self,owner,mode="screen",policy=GrowthPolicy(),predictive=PredictivePolicy(),seed=0):
        super().__init__(owner,mode,policy,seed)
        self.predictive=predictive
        self.model=ValuePredictor(predictive)
        self.archive=RetentionArchive(predictive)
        self._observed=[]
        self.forecast=None
        self.actual_probe_ticks=0
        self.nominal_probe_ticks=0
        self.retention_nominal_ticks=0
        self.proofs=0
        self.retention_proofs=0
        self.retention_pairs=0
        self.forecast_ns=0
        self.cone_ns=0
        self.forecast_receipt=()

    def train(self,e,*,nomination_window):
        r=super().train(e,nomination_window=nomination_window)
        start=perf_counter_ns()
        if nomination_window:
            if len(self._observed)>=32:raise ValueError("nomination observation bound")
            self._observed.append((e,r["pre"]))
        if self.mode=="protected":self.archive.observe(e,r["utility"])
        self.controller_ns+=perf_counter_ns()-start
        return r

    def _cone(self,edit):
        return CausalCone(*self.graph(),self.owner.zone_targets.numpy(),
                          self.owner.zone_connection_weights.numpy(),edit)

    def nominate(self):
        if self.pending is not None or not self.native._rewarded:raise ValueError("nomination boundary")
        start=perf_counter_ns()
        rank=self.ledger.rank(*self.graph())
        self.forecast=None;self.forecast_receipt=()
        self.pending=rank[0] if rank else None
        if self.mode!="screen" and rank:
            forecasts=[]
            for n in rank[:self.predictive.beam]:
                try:edit=make_edit(*self.graph(),n,self.policy)
                except ValueError:continue
                q=self.model.forecast(edit,self._cone(edit),self._observed)
                forecasts.append((n,q))
            if forecasts:
                # A forecast can rank candidates, NEVER authorize installation.
                ranked=sorted(forecasts,key=lambda a:-a[1].priority)
                self.pending,self.forecast=ranked[0]
                self.forecast_receipt=tuple(q for _,q in ranked)
        self.ledger.clear();self._delivered.clear();self._observed.clear()
        self.forecast_ns+=perf_counter_ns()-start
        return self.pending,tuple(rank)

    def _certificates(self,edit,es):
        t=perf_counter_ns();cone=self._cone(edit)
        out=tuple(cone.classify(e.episode_id,e.pulses,e.credit) for e in es)
        self.cone_ns+=perf_counter_ns()-t
        return out

    @torch.no_grad()
    def _paired(self,edit,es,certs):
        """Both actual arms are executed only for uncertified samples.
        Null fields in receipts mean PROVED ZERO difference, never fabricated
        output of an unexecuted native twin.
        """
        start=perf_counter_ns()
        state=(self.owner.total_steps,self.owner.total_updates,self.owner.last_tick_id)
        base=digest(self.owner,self.generations)
        off=self.native.snapshot();on=self.native.snapshot();g=self.generations.copy()
        install(on.recurrent_targets.numpy(),on.recurrent_connection_weights.numpy(),g,edit)
        a=[];b=[];delta=[];ticks=0
        for e,c in zip(es,certs):
            if c.no_credit_influence:a.append(None);b.append(None);delta.append(0.);continue
            _,u=replay(off,e);_,v=replay(on,e)
            a.append(u);b.append(v);delta.append(v-u);ticks+=2*len(e.pulses)
        install(on.recurrent_targets.numpy(),on.recurrent_connection_weights.numpy(),g,edit,reverse=True)
        assert digest(on,g)==base
        assert digest(self.owner,self.generations)==base
        assert state==(self.owner.total_steps,self.owner.total_updates,self.owner.last_tick_id)
        self.probe_ns+=perf_counter_ns()-start
        self.actual_probe_ticks+=ticks
        return tuple(a),tuple(b),tuple(delta),ticks

    @torch.no_grad()
    def validate(self):
        if not self.native._rewarded:raise ValueError("validation boundary")
        n=self.pending;self.pending=None
        es=tuple(self._delivered.values());self._delivered.clear()
        base=digest(self.owner,self.generations)
        rec=dict(nomination=n,before_sha256=base,after_sha256=base,edit=None,verdict=None,
            reason="no_candidate",probe_ticks=0,actual_probe_ticks=0,nominal_ticks=0,
            ids=tuple(e.episode_id for e in es),off=(),on=(),certificates=(),
            rollback_exact=None,forecast=self.forecast,forecasts=self.forecast_receipt,
            calibration_before=dict(self.model.scale),calibration_after=dict(self.model.scale),
            tokens_before=self.budget.tokens,tokens_after=self.budget.tokens,
            retention_ids=(),retention_certificates=(),retention_off=(),retention_on=(),
            retention_overlap=0,retention_nominal_ticks=0,retention_probe_ticks=0,
            retention_veto=False)
        if n is None:return rec
        if not es or any(e.episode_id<=n.cutoff for e in es):raise ValueError("not later credit")
        if not self.budget.can_edit():rec["reason"]="energy_or_edit_cap";return rec
        try:edit=make_edit(*self.graph(),n,self.policy)
        except ValueError:rec["reason"]="stale_or_protected";return rec
        rec["edit"]=edit
        certs=self._certificates(edit,es)
        nominal=2*sum(c.ticks for c in certs)
        actual=2*sum(c.ticks for c in certs if not c.no_credit_influence)
        rec.update(nominal_ticks=nominal,certificates=certs)
        # Exact compatibility arm reserves identical logical tokens as Wave50
        # and deliberately does NOT reinvest saved work. Auction arms charge
        # actual executed ticks. Distinguish reservations from physical work.
        charge=nominal if self.mode=="screen" else actual
        if charge and not self.budget.can_probe(charge):
            rec["reason"]="probe_budget";return rec
        if charge:self.budget.charge_probe(charge)
        self.nominal_probe_ticks+=nominal
        self.proofs+=sum(c.no_credit_influence for c in certs)
        a,b,d,ticks=self._paired(edit,es,certs)
        assert ticks==actual
        verdict=assess(n,rec["ids"],(0.,)*len(d),d,self.policy)
        rec.update(verdict=verdict,reason=verdict.reason,off=a,on=b,probe_ticks=charge,
                   actual_probe_ticks=ticks,rollback_exact=True,tokens_after=self.budget.tokens)
        if self.forecast is not None:
            self.model.settle(self.forecast,verdict.mean_gain)
            rec["calibration_after"]=dict(self.model.scale)
        if not verdict.accepted:
            self.budget.check();return rec
        if self.mode=="protected":
            memories,overlap=self.archive.select(n.cutoff,es)
            old=tuple(x.episode for x in memories)
            rec.update(retention_ids=tuple(e.episode_id for e in old),retention_overlap=overlap)
            if old:
                rc=self._certificates(edit,old)
                rnom=2*sum(c.ticks for c in rc)
                rt=2*sum(c.ticks for c in rc if not c.no_credit_influence)
                rec.update(retention_certificates=rc,retention_nominal_ticks=rnom)
                if rt and not self.budget.can_probe(rt):
                    rec["reason"]="retention_budget";self.budget.check();return rec
                if rt:self.budget.charge_probe(rt)
                self.retention_nominal_ticks+=rnom
                self.retention_proofs+=sum(c.no_credit_influence for c in rc)
                self.retention_pairs+=sum(not c.no_credit_influence for c in rc)
                c,d,_,actual_old=self._paired(edit,old,rc)
                assert actual_old==rt
                measured=[(a,b) for a,b in zip(c,d) if a is not None]
                veto=retention_veto(tuple(x[0] for x in measured),tuple(x[1] for x in measured),self.predictive)
                rec.update(retention_off=c,retention_on=d,retention_probe_ticks=rt,
                    probe_ticks=charge+rt,actual_probe_ticks=ticks+rt,
                    tokens_after=self.budget.tokens,retention_veto=veto)
                if veto:
                    rec["reason"]="retention_veto";self.budget.check();return rec
        start=perf_counter_ns()
        self.budget.charge_edit()
        self._install(edit)
        rec["after_sha256"]=digest(self.owner,self.generations)
        assert rec["after_sha256"]!=base
        self.events.append(edit);rec["tokens_after"]=self.budget.tokens
        self.budget.check();self.controller_ns+=perf_counter_ns()-start
        return rec
