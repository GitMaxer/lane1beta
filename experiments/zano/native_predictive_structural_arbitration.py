"""Wave55: causal forecasts of the private organism's local state. Shadow
arm records predictions without action. Prediction changes nomination only;
complete coverage/replay, harmful-gain veto, budget and rollback inherited.
"""
from time import perf_counter_ns
from recurrent_neurogenesis import DemandLedger,GrowthPolicy
from self_organizing_context import LifePolicy
from native_contextual_topological_engrams import BankGrowth
from native_evidence_adaptive_plasticity import EvidenceSession
from evidence_adaptive_plasticity import EvidencePolicy,CoverageWindow
from predictive_structural_arbitration import ArbitrationPolicy,SelfStateHistory,WaitingPairs,priority


class PredictionSession(EvidenceSession):
    MODES55=("shadow","predictive_rank","predictive_full")
    def __init__(self,owner,mode="predictive_full",life=LifePolicy(slots=3),
                 growth=GrowthPolicy(),block=8,fast=4,fast_max=3,coverage=EvidencePolicy(),
                 arbitration=ArbitrationPolicy()):
        if mode not in self.MODES55 or type(arbitration) is not ArbitrationPolicy:
            raise ValueError("arbitration mode")
        if not 2<=growth.min_positive<=coverage.maximum:raise ValueError("coverage requirement")
        super().__init__(owner,"coverage",life,growth,block,fast,fast_max,coverage)
        self.mode55=mode;self.arbitration=arbitration;self.histories={};self.waiters={}
        self.global_history=SelfStateHistory(owner.n_population,arbitration)
        self.pending_predictions={};self.prediction_ns=0
        self.early_deferrals=0;self.rank_changes=0;self.fair_turns=0

    def _transfers(self,d):
        ts=super()._transfers(d)
        for t in ts:
            if t.kind in ("archive_evict","archive_expire"):
                self.histories.pop(t.uid,None);self.waiters.pop(t.uid,None);self.pending_predictions.pop(t.uid,None)
        return ts

    @property
    def predictive_bytes(self):
        # Normalized bitmap/state + waiting-map payload only (not Python
        # overhead or one pending forecast object per UID).
        return self.global_history.payload_bytes+sum(h.payload_bytes for h in self.histories.values())+sum(w.payload_bytes for w in self.waiters.values())

    def train(self,trial):
        self._earned_before=self.budget.earned;self._state_rec=None;self._choice=None
        q=super().train(trial)
        q.update(state_prediction=self._state_rec,arbitration=self._choice,prediction_bytes=self.predictive_bytes)
        return q

    def _forecast(self,uid,n):
        c=self.coverage_policy;g=self.growth
        return self.histories[uid].contact(n.source,n.target,c.minimum,c.maximum,g.min_positive,
            self.budget.tokens,g.token_cap,g.edit_cost,g.max_probe_ticks-self.budget.probe_ticks)

    def _observe(self,uid,sample,pre,post,credit):
        t=perf_counter_ns();cur=sample.episode.episode_id
        h=self.histories.setdefault(uid,SelfStateHistory(self.owner.n_population,self.arbitration))
        minted=self.budget.earned-self._earned_before;ticks=len(sample.episode.pulses)
        # Forecasts are issued using earlier admitted episodes only. Current
        # UID is observed, but current mint/ticks are not used in prediction.
        self._state_rec=dict(local=h.state(),global_prior=self.global_history.state(),actual_minted=minted,actual_ticks=ticks)
        for state in (h,self.global_history):state.observe(cur,pre,credit,self.growth.source_floor,minted,ticks)
        self.prediction_ns+=perf_counter_ns()-t
        if self.mode55=="shadow" or uid in self.windows:
            rec=super()._observe(uid,sample,pre,post,credit)
            if rec and rec["kind"]=="nominate" and rec["nomination"]:
                t=perf_counter_ns();p=self._forecast(uid,rec["nomination"])
                self.pending_predictions[uid]=p;rec["prediction"]=p
                self.prediction_ns+=perf_counter_ns()-t
            elif rec and rec["kind"]=="validate":
                rec["prediction"]=self.pending_predictions.pop(uid,None)
            return rec
        # Nomination stage only; exactly the same signed DemandLedger.
        t=perf_counter_ns();b=self.banks.setdefault(uid,BankGrowth(DemandLedger(self.owner.n_population,self.growth)))
        b.count+=1;b.ledger.observe(cur,pre,post,credit)
        early=(self.mode55=="predictive_full" and b.count==self.fast and self.fast_attempts.get(uid,0)<self.fast_max)
        if not early and b.count!=self.standard:
            self.controller_ns+=perf_counter_ns()-t;return None
        rank=b.ledger.rank(*self.graph())
        waiter=self.waiters.setdefault(uid,WaitingPairs(self.arbitration))
        if early:
            cs=[(n,tuple(w.uid for w in ws),ws) for n,ws in self.consensus.candidates(uid,rank,self.store)]
        else:
            cs=[(n,ds,()) for n,ds in self.donors.candidates(uid,rank)]
        rows=[];choices=[]
        for n,ds,ws in cs:
            p=self._forecast(uid,n);age=waiter.age(n)
            allowed=(not early or (p.history>=self.arbitration.early_history and p.p8>=self.arbitration.early_probability and p.affordable))
            key=priority(n,p,ds,age,self.arbitration)
            rows.append(dict(nomination=n,donors=ds,consensus=ws,prediction=p,age=age,priority=key,allowed=allowed))
            if allowed:choices.append((n,ds,ws,p,key,age))
        selected=max(choices,key=lambda x:x[4]) if choices else None # stable inherited tie order
        self._choice=dict(early=early,cutoff=cur,rows=tuple(rows),selected=selected[0] if selected else None)
        if early and not selected:
            self.early_deferrals+=bool(cs);self.prediction_ns+=perf_counter_ns()-t;return None
        b.pending,b.donors,witnesses,p,_,age=selected if selected else (None,(),(),None,(),0)
        if selected:
            self.rank_changes+=bool(cs and b.pending!=cs[0][0])
            self.fair_turns+=age>=self.arbitration.wait_limit
            self.pending_predictions[uid]=p
        # Early deferral does not modify waiting ages; accrue only at an
        # actual nomination, on the full standard eligible ranking.
        if not early:waiter.settle(rank,b.pending)
        span=self.fast if early else self.standard
        if early:
            self.fast_attempts[uid]=self.fast_attempts.get(uid,0)+1;self.fast_nominations+=1
        self.windows[uid]=(span,witnesses);b.ledger.clear()
        if b.pending is not None:
            self.coverage_windows[uid]=CoverageWindow(b.pending.cutoff,self.growth.source_floor,self.growth.min_positive,self.coverage_policy)
        self.prediction_ns+=perf_counter_ns()-t
        return dict(kind="nominate",uid=uid,ranking=rank,nomination=b.pending,donors=b.donors,
                    graph=self.graph_receipt(),span=span,accelerated=bool(witnesses),consensus=witnesses,
                    coverage_policy=self.coverage_policy,prediction=p)
