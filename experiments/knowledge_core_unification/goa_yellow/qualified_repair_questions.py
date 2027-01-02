"""Same-call current local repair + independently verified question plan."""
from dataclasses import dataclass
from .proofs import MAX_WORK
from .repair_reasoning import certified_repair_analysis
from .repair_perspective import certified_perspective
from .repair_questions import QuestionBudget,plan_questions,verify_question_plan

@dataclass(frozen=True)
class QualifiedRepairQuestions:
    status:str
    reason:str
    source:object
    diagnostic:object|None
    verification:object|None
    qualified_plan:object|None
    work_units:int
    budget:int
    truth_probability:bool=False
    source_authority:bool=False
    hkb_support:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False


def read_repair_questions(binding,world,pin,query,laws,*,total_work_units,max_questions,
                          method='exact_capacity',hypothesis=None):
    if (type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK
        or type(max_questions) is not int or not 0<=max_questions<=4
        or method not in ('exact','exact_capacity','greedy_minimax','greedy_information','slot_degree')):
        raise ValueError('bounded conditional question intent')
    if hypothesis is None:
        source=certified_repair_analysis(binding,world,pin,query,laws,total_work_units=total_work_units,
                                         shared=True,indexed=True,completeness_mode='partition')
    else:
        source=certified_perspective(binding,world,pin,query,laws,hypothesis,total_work_units=total_work_units)
    work=source.work;plan=check=None
    def finish(status,reason,qualified=None):
        out=QualifiedRepairQuestions(status,reason,source,plan,check,qualified,work,total_work_units)
        if work>total_work_units:raise AssertionError('question total budget exceeded')
        return out
    if not source.complete or source.result is None or (hypothesis is not None and not source.admissible):
        return finish('unqualified',source.reason)
    plan=plan_questions(binding,world,laws,source.result,pin=pin,query=query,hypothesis=hypothesis,
                        budget=QuestionBudget(max_work_units=total_work_units-work,max_questions=max_questions),
                        method=method)
    work+=plan.work
    if not plan.plan_complete:return finish('unqualified',plan.reason)
    check=verify_question_plan(binding,world,laws,source.result,plan,pin=pin,query=query,hypothesis=hypothesis,
                   budget=QuestionBudget(max_work_units=total_work_units-work,max_questions=max_questions),
                   check_optimal=method in ('exact','exact_capacity'))
    work+=check.work
    if not check.ok or (method in ('exact','exact_capacity') and not check.optimality_checked):
        return finish('unqualified',check.reason)
    return finish('no_question' if plan.status=='no_question' else 'conditional_question_plan',check.reason,plan)
