"""Public same-call three-stage structural interval with final full audit.

Current HKB view is independently verified and graph built in the issuer;
no FactGraph or previous certificate accepted from caller. First/final full
audits, middle internal checked delta, final escrow. A verified interval
is never an HKB fact or native execution permission.
"""
from dataclasses import dataclass
from .incremental_interval_delta import issue_delta_interval

@dataclass(frozen=True)
class HybridIntervalRead:
    status:str
    reason:str
    final:object|None
    stages:tuple
    verification_work:int
    pair_work:int
    build_work:int
    identity_work:int
    solver_work:int
    audit_work:int
    budget:int
    execution_permitted:bool=False
    write_permitted:bool=False

    @property
    def work_units(self):
        return self.verification_work+self.pair_work+self.build_work+self.identity_work+self.solver_work+self.audit_work

    @property
    def independently_optimal(self):return self.final is not None and self.final.lower==self.final.upper


def read_hybrid_interval(binding,world,view,*,owner,verification_budget,total_budget):
    token=object()
    issue=issue_delta_interval(binding,world,view,owner=owner,token=token,
                  verification_budget=verification_budget,total_budget=total_budget)
    stages=[];qualified=None;solver=audit=used=0
    def finish(status,reason):
        r=HybridIntervalRead(status,reason,qualified,tuple(stages),issue.verification_work,
              issue.pair_work,issue.build_work,issue.identity_work,solver,audit,total_budget)
        if r.work_units>total_budget:raise AssertionError('hybrid interval total work')
        return r
    if issue.session is None:return finish('unqualified',issue.status)
    session=issue.session;n=len(view.edges);cap=total_budget-issue.work_units
    allowances=(min(cap//3,24*n),min(cap//3,48*n),cap)
    last=None
    for i,allowance in enumerate(allowances):
        if cap-used<=0 or (last is not None and last.lower==last.upper and last.final_verified):break
        op=session.advance_final_hybrid if i==2 else session.advance_hybrid
        step=op(world,token=token,budget=min(allowance,cap-used))
        stages.append(step);used=step.total_work
        solver+=step.solver_work;audit+=step.delta_verify_work+step.full_audit_work
        if step.status.startswith('refused'):
            return finish('unqualified',step.status)
        if step.ok:last=step
    if used!=solver+audit:raise AssertionError('hybrid interval stage ledger')
    if last is None or not last.final_verified:return finish('unqualified','no_final_full_audit')
    # No session/graph token retained by this public result.
    qualified=last
    return finish('compatibility_interval','equal_certified_bounds' if last.lower==last.upper else 'bounded_certified_gap')
