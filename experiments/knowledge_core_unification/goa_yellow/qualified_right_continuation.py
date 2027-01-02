"""One explicit same-call staged right-linear query. No public live handle."""
from dataclasses import dataclass
from .right_recursive_continuation import issue_right_continuation
from .proofs import MAX_WORK

@dataclass(frozen=True)
class QualifiedRightContinuation:
    status:str
    reason:str
    result:object|None
    stages:tuple
    work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False


def read_right_staged(binding,world,pin,query,laws,*,total_work_units,
                      admission_budget,verification_reserve,stage_caps):
    if (type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK
        or type(admission_budget) is not int or admission_budget<0
        or type(verification_reserve) is not int or verification_reserve<0
        or type(stage_caps) is not tuple or not 1<=len(stage_caps)<=8
        or any(type(x) is not int or x<0 for x in stage_caps)):
        raise ValueError('explicit bounded staged continuation')
    if verification_reserve>total_work_units:
        return QualifiedRightContinuation('hypothesis','final_reserve_unavailable',None,(),0,False)
    token=object();issue=issue_right_continuation(binding,world,pin,query,laws,token=token,
                  total_work_units=total_work_units,admission_budget=admission_budget,
                  verification_reserve=verification_reserve)
    if issue.session is None:
        return QualifiedRightContinuation(issue.status,issue.reason,None,(),issue.work,False)
    session=issue.session;steps=[];work=issue.work;status='hypothesis';reason='no_final_certificate';result=None
    for i,cap in enumerate(stage_caps):
        if work>=total_work_units:break
        op=session.advance_final if i==len(stage_caps)-1 else session.advance
        step=op(world,token=token,budget=min(cap,total_work_units-work))
        steps.append(step);work=step.total_work;status,reason=step.status,step.reason
        if step.complete:
            result=step.result;break
        if step.status=='refused':break
    assert work<=total_work_units
    # Retain only diagnostic step receipts, no internal mutable solver or token.
    if result is None:return QualifiedRightContinuation(status,reason,None,tuple(steps),work,False)
    return QualifiedRightContinuation(status,reason,result,tuple(steps),work,True)
