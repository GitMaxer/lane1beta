"""Wave57 private native adapter. Compare early/standard timing only. Every
installation remains under Wave54-56 signed evidence, native replay, harm
veto, generation protection, energy cap and rollback. No future tape in API.
"""
from time import perf_counter_ns
from recurrent_neurogenesis import GrowthPolicy
from self_organizing_context import LifePolicy
from evidence_adaptive_plasticity import EvidencePolicy,CoverageWindow
from predictive_structural_arbitration import ArbitrationPolicy
from predictive_interoceptive_dynamics import InteroceptionPolicy
from native_predictive_interoceptive_dynamics import InteroceptiveSession
from counterfactual_interoceptive_control import ControlPolicy,VerdictRate,state_scenarios,compare_actions


class ControlSession(InteroceptiveSession):
    MODES57=("control_shadow","control_nominal","control_robust")
    def __init__(self,owner,mode="control_robust",life=LifePolicy(slots=3),growth=GrowthPolicy(),
                 block=8,fast=4,fast_max=3,coverage=EvidencePolicy(),
                 arbitration=ArbitrationPolicy(),interoception=InteroceptionPolicy(),control=ControlPolicy()):
        if mode not in self.MODES57 or type(control) is not ControlPolicy:raise ValueError("control mode")
        super().__init__(owner,"renewal_early",life,growth,block,fast,fast_max,coverage,arbitration,interoception)
        self.mode57=mode;self.control=control;self.rates={};self.global_rate=VerdictRate(control)
        self.open_controls={};self.control_ns=0
        self.control_decisions=0;self.control_early=0;self.control_changed=0;self.control_settled=0;self.control_censored=0

    def _transfers(self,d):
        ts=super()._transfers(d)
        for t in ts:
            if t.kind in ("archive_evict","archive_expire"):
                self.rates.pop(t.uid,None)
                if self.open_controls.pop(t.uid,None) is not None:self.control_censored+=1
        return ts

    @property
    def control_payload(self):
        # Normalized retained per-verdict flags + fixed pending action summary
        # (UID/ID/source/target/slot/generation, age, action, forecasts).
        # Not Python RSS, transient plan rows or audit receipt memory.
        return 2*(len(self.global_rate.rows)+sum(len(x.rows) for x in self.rates.values()))+160*len(self.open_controls)

    def train(self,trial):
        self._controlrec=None
        q=super().train(trial);t=perf_counter_ns()
        uid=q["uid"];v=q["structure"];settlement=None
        if uid in self.open_controls:
            pending=self.open_controls[uid]
            if q["episode_id"]>pending["cutoff"]:pending["elapsed"]+=1
            if v and v["kind"]=="validate":
                p=self.open_controls.pop(uid);n=v["nomination"]
                same=bool(n and (n.source,n.target,n.slot,n.generation)==p["contact"])
                cov=v.get("coverage");accepted=bool(v["verdict"] and v["verdict"].accepted)
                settlement=dict(cutoff=p["cutoff"],uid=uid,action=p["action"],contact=p["contact"],
                    same_candidate=same,elapsed=p["elapsed"],forecast=p["forecast"],nomination=n,
                    covered=bool(cov and cov["status"]=="covered"),paid=bool(v["verdict"]),
                    accepted=accepted,actual_ticks=v["actual_ticks"],nominal_ticks=v["nominal_ticks"],
                    tokens=self.budget.tokens,reason=v["reason"])
                self.control_settled+=1
        if v and v["kind"]=="validate" and v["verdict"] is not None:
            for rate in (self.rates.setdefault(uid,VerdictRate(self.control)),self.global_rate):
                rate.observe(v["verdict"].accepted,bool(v["accelerated"]))
        q.update(control_decision=self._controlrec,control_settlement=settlement,control_bytes=self.control_payload)
        self.control_ns+=perf_counter_ns()-t
        return q

    def _choose(self,baseline,candidate,plan):
        # Preserve baseline shadow physically. Nominal/robust choose timing for
        # one signed candidate only, never re-rank the standard ledger.
        if self.mode57=="control_shadow":return baseline is not None
        return bool(candidate and plan and plan["nominal_early" if self.mode57=="control_nominal" else "robust_early"])

    def _observe(self,uid,sample,pre,post,credit):
        b=self.banks.get(uid)
        early=(uid not in self.windows and b is not None and b.count+1==self.fast
               and self.fast_attempts.get(uid,0)<self.fast_max)
        if not early:return super()._observe(uid,sample,pre,post,credit)
        # Reuse Wave56 causal update and Wave54 ordinary ledger accumulation
        # exactly once, then inspect its already delivered evidence.
        mode=self.mode56;self.mode56="intero_shadow"
        try:rec=super()._observe(uid,sample,pre,post,credit)
        finally:self.mode56=mode
        assert rec is None and b.count==self.fast
        t=perf_counter_ns();cur=sample.episode.episode_id
        rank=b.ledger.rank(*self.graph());cs=self.consensus.candidates(uid,rank,self.store)
        rows=[];baseline=None;first=None
        for n,ws in cs:
            p=self._predict(uid,n);pr=p["renewal"];reason="eligible"
            if pr.history<self.arbitration.early_history:reason="history"
            elif pr.p8<self.arbitration.early_probability:reason="low_probability"
            elif not pr.affordable:reason="forecast_budget"
            rows.append(dict(nomination=n,consensus=ws,forecast=p,model="renewal",reason=reason))
            if first is None and pr.history>=self.arbitration.early_history:first=(n,ws,p)
            if baseline is None and reason=="eligible":baseline=(n,ws,p)
        candidate=baseline if baseline is not None else first;plan=None;local=None;global_rate=None;scope=None
        if candidate:
            n,ws,p=candidate;g=self.growth;c=self.coverage_policy
            local=self.rates.setdefault(uid,VerdictRate(self.control)).snapshot();global_rate=self.global_rate.snapshot()
            scope="local" if local["count"]>=self.control.local_reports else "global"
            rate=(local if scope=="local" else global_rate)["rate"]
            plan=compare_actions(p["hazard"],state_scenarios(self.histories[uid],p["state"],self.control),
                self.budget.tokens,g.token_cap,g.edit_cost,g.max_probe_ticks-self.budget.probe_ticks,
                self.budget.edits<g.max_edits,rate,self.standard-self.fast,c.minimum,c.maximum,g.min_positive,self.control)
        take=self._choose(baseline,candidate,plan);assert not take or candidate is not None
        selected=candidate if take else None
        self._earlyrec=dict(cutoff=cur,rows=tuple(rows),selected=selected[0] if selected else None)
        if candidate:
            assert uid not in self.open_controls
            n,ws,p=candidate;action="early" if take else "wait"
            self._controlrec=dict(cutoff=cur,uid=uid,nomination=n,baseline=baseline[0] if baseline else None,
                local_rate=local,global_rate=global_rate,rate_scope=scope,plan=plan,action=action)
            self.open_controls[uid]=dict(cutoff=cur,contact=(n.source,n.target,n.slot,n.generation),
                action=action,elapsed=0,forecast=plan[action])
            self.control_decisions+=1;self.control_early+=take;self.control_changed+=take!=bool(baseline)
        if selected is None:
            self.early_deferrals56+=bool(cs);self.control_ns+=perf_counter_ns()-t
            return None
        n,witnesses,p=selected;b.pending=n;b.donors=tuple(w.uid for w in witnesses)
        self.fast_attempts[uid]=self.fast_attempts.get(uid,0)+1;self.fast_nominations+=1
        self.windows[uid]=(self.fast,witnesses);b.ledger.clear()
        self.coverage_windows[uid]=CoverageWindow(n.cutoff,self.growth.source_floor,self.growth.min_positive,self.coverage_policy)
        rec=dict(kind="nominate",uid=uid,ranking=rank,nomination=n,donors=b.donors,graph=self.graph_receipt(),
                 span=self.fast,accelerated=True,consensus=witnesses,coverage_policy=self.coverage_policy)
        self._attach_nomination(uid,rec,p);self.control_ns+=perf_counter_ns()-t
        return rec
