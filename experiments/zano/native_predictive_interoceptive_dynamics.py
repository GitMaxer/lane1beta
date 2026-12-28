"""Wave56 private native adapter. Shadow parity with Wave54; active variants
only gate early live-consensus nomination, preserve standard candidate order,
Wave54 coverage, paired native causal test, rollback and actual energy cap.
"""
from time import perf_counter_ns
from recurrent_neurogenesis import DemandLedger,GrowthPolicy
from self_organizing_context import LifePolicy
from native_contextual_topological_engrams import BankGrowth
from native_evidence_adaptive_plasticity import EvidenceSession
from native_predictive_structural_arbitration import PredictionSession
from predictive_structural_arbitration import ArbitrationPolicy,SelfStateHistory
from evidence_adaptive_plasticity import EvidencePolicy,CoverageWindow
from predictive_interoceptive_dynamics import InteroceptionPolicy,InteroceptiveBank,Reliability,forecasts


class InteroceptiveSession(PredictionSession):
    MODES56=("intero_shadow","renewal_early","confident_early")
    def __init__(self,owner,mode="confident_early",life=LifePolicy(slots=3),growth=GrowthPolicy(),
                 block=8,fast=4,fast_max=3,coverage=EvidencePolicy(),
                 arbitration=ArbitrationPolicy(),interoception=InteroceptionPolicy()):
        if mode not in self.MODES56 or type(interoception) is not InteroceptionPolicy:
            raise ValueError("interoception mode")
        super().__init__(owner,"shadow",life,growth,block,fast,fast_max,coverage,arbitration)
        self.mode56=mode;self.interoception=interoception;self.internal={};self.local_reliability={}
        self.global_reliability=Reliability(interoception);self.pending_intero={}
        self.intero_ns=0;self.early_deferrals56=0;self.confidence_deferrals=0;self.regime_deferrals=0

    def _transfers(self,d):
        ts=super()._transfers(d)
        for t in ts:
            if t.kind in ("archive_evict","archive_expire"):
                self.internal.pop(t.uid,None);self.local_reliability.pop(t.uid,None);self.pending_intero.pop(t.uid,None)
        return ts

    @property
    def intero_payload(self):
        # Numeric observation/discounted-loss and calibration payload only;
        # excludes fixed object metadata, pending forecasts and Python RSS.
        return (sum(8*len(e.rows)+24 for b in self.internal.values() for e in b.experts.values())
                +25*(len(self.global_reliability.rows)+sum(len(x.rows) for x in self.local_reliability.values())))

    def train(self,trial):
        self._interorec=None;self._earlyrec=None
        q=super().train(trial)
        q.update(intero_state=self._interorec,intero_early=self._earlyrec,intero_bytes=self.intero_payload)
        return q

    def _predict(self,uid,n):
        c=self.coverage_policy;g=self.growth
        p=forecasts(self.histories[uid],self.internal[uid],n.source,n.target,c.minimum,c.maximum,g.min_positive,
                    self.budget.tokens,g.token_cap,g.edit_cost,g.max_probe_ticks-self.budget.probe_ticks,self.interoception)
        l=self.local_reliability[uid].snapshot();a=self.global_reliability.snapshot()
        source="local" if l["count"]>=self.interoception.min_reports else "global"
        return dict(**p,local_reliability=l,global_reliability=a,confidence_source=source,
                    winner=(l if source=="local" else a)["winner"])

    def _attach_nomination(self,uid,rec,p=None):
        if rec["nomination"] is not None:
            p=p if p is not None else self._predict(uid,rec["nomination"])
            self.pending_intero[uid]=p;rec["prediction"]=p["stationary"];rec["intero_prediction"]=p
        return rec

    def _attach_validation(self,uid,rec):
        p=self.pending_intero.pop(uid,None);rec["intero_prediction"]=p;rec["prediction"]=p["stationary"] if p else None
        if p and rec.get("coverage"):
            cov=rec["coverage"];y=bool(cov["status"]=="covered" and len(rec["ids"])<=min(8,self.coverage_policy.maximum))
            for model,scope in ((self.local_reliability[uid],"local"),(self.global_reliability,"global")):
                model.settle(y,p["renewal"].p8,p["adaptive_stationary"].p8,p[scope+"_reliability"]["baseline"])
        return rec

    def _observe(self,uid,sample,pre,post,credit):
        t=perf_counter_ns();cur=sample.episode.episode_id
        h=self.histories.get(uid)
        if h is None:h=SelfStateHistory(self.owner.n_population,self.arbitration);self.histories[uid]=h
        if uid not in self.internal:
            self.internal[uid]=InteroceptiveBank(self.interoception);self.local_reliability[uid]=Reliability(self.interoception)
        minted=self.budget.earned-self._earned_before;ticks=len(sample.episode.pulses)
        # Forecasts of this settled sample were derived from the prior state,
        # before this sample is admitted to any history.
        self._state_rec=dict(local=h.state(),global_prior=self.global_history.state(),actual_minted=minted,actual_ticks=ticks)
        self._interorec=self.internal[uid].observe(cur,minted,ticks,pre,post,self.growth.source_floor)
        for hist in (h,self.global_history):hist.observe(cur,pre,credit,self.growth.source_floor,minted,ticks)
        self.intero_ns+=perf_counter_ns()-t
        b=self.banks.get(uid)
        early=(self.mode56!="intero_shadow" and uid not in self.windows and b is not None and
               b.count+1==self.fast and self.fast_attempts.get(uid,0)<self.fast_max)
        if not early:
            rec=EvidenceSession._observe(self,uid,sample,pre,post,credit)
            if rec:
                t=perf_counter_ns()
                rec=self._attach_nomination(uid,rec) if rec["kind"]=="nominate" else self._attach_validation(uid,rec)
                self.intero_ns+=perf_counter_ns()-t
            return rec
        # Early inspection of exactly the already-locally-supported ledger.
        # If blocked, current sample is retained; Wave54 standard nomination
        # remains at count=8 with its original donor/ranking ordering.
        t=perf_counter_ns();b.count+=1;b.ledger.observe(cur,pre,post,credit)
        rank=b.ledger.rank(*self.graph())
        cs=self.consensus.candidates(uid,rank,self.store)
        rows=[];winner=None
        for n,ws in cs:
            p=self._predict(uid,n);model="renewal" if self.mode56=="renewal_early" else p["winner"]
            reason="eligible"
            if model is None:reason="untrusted"
            elif self.mode56=="confident_early" and any(p["state"][k].unsettled for k in ("minted","ticks")):reason="regime_unsettled"
            else:
                pr=p[model]
                if pr.history<self.arbitration.early_history:reason="history"
                elif pr.p8<self.arbitration.early_probability:reason="low_probability"
                elif not pr.affordable:reason="forecast_budget"
            rows.append(dict(nomination=n,consensus=ws,forecast=p,model=model,reason=reason))
            if reason=="eligible" and winner is None:winner=(n,ws,p)
        self._earlyrec=dict(cutoff=cur,rows=tuple(rows),selected=winner[0] if winner else None)
        if winner is None:
            self.early_deferrals56+=bool(cs)
            self.confidence_deferrals+=bool(cs and any(x["reason"]=="untrusted" for x in rows))
            self.regime_deferrals+=bool(cs and any(x["reason"]=="regime_unsettled" for x in rows))
            self.intero_ns+=perf_counter_ns()-t;return None
        n,witnesses,p=winner;b.pending=n;b.donors=tuple(w.uid for w in witnesses)
        self.fast_attempts[uid]=self.fast_attempts.get(uid,0)+1;self.fast_nominations+=1
        self.windows[uid]=(self.fast,witnesses);b.ledger.clear()
        self.coverage_windows[uid]=CoverageWindow(n.cutoff,self.growth.source_floor,self.growth.min_positive,self.coverage_policy)
        rec=dict(kind="nominate",uid=uid,ranking=rank,nomination=n,donors=b.donors,graph=self.graph_receipt(),
                 span=self.fast,accelerated=True,consensus=witnesses,coverage_policy=self.coverage_policy)
        self._attach_nomination(uid,rec,p);self.intero_ns+=perf_counter_ns()-t
        return rec
