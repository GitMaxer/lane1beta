"""Independent current-HKB explanation of relaxed compatibility evidence debt.

A missing compatibility pair is *unknown*, not a false fact or an invented
relation. This analysis identifies exact current typed observation references
that lack local joint compatibility under the declared GOA policy. Nothing is
written to HKB; it cannot establish that an external observation would suffice
or that the pair ought to be compatible.
"""
from dataclasses import dataclass
from itertools import combinations
from .cognitive_menu import CognitiveResult,GraphIntent
from .extraction import EdgeRef,ExtractionBudget,verify_current_view
from .fact_compatibility import _pair
from .operators import SearchResult

@dataclass(frozen=True)
class GapEvidence:
    left:EdgeRef
    right:EdgeRef
    status:str='unknown_local_compatibility'
    # No proposed new relation, no fabricated disconfirmation or source.
    required_evidence:str='explicit_current_compatible_observation'

@dataclass(frozen=True)
class HypothesisGaps:
    owner:str
    generation:str
    context:str
    budget:int
    status:str
    reason:str
    verification_work:int
    pair_work:int
    gaps:tuple[GapEvidence,...]
    witness:tuple[str,...]
    execution_permitted:bool=False
    @property
    def work_units(self):return self.verification_work+self.pair_work


def explain_hypothesis(world,intent:GraphIntent,result:CognitiveResult,*,budget:int):
    if type(budget) is not int or budget<0:raise ValueError('nonnegative audit cap required')
    if not isinstance(intent,GraphIntent) or not isinstance(result,CognitiveResult):raise ValueError('typed graph intent/result required')
    req=intent.request;owner,generation,context=req.owner,req.generation,req.context
    vw=pw=0
    def finish(status,why,gaps=(),witness=()):
        if vw+pw>budget:raise AssertionError('gap audit cap exceeded')
        return HypothesisGaps(owner,generation,context,budget,status,why,vw,pw,tuple(gaps),tuple(witness))
    if (intent.purpose not in ('kplex_hypothesis','quasiclique_hypothesis') or
        result.purpose!=intent.purpose or result.status!='hypothesis' or result.execution_permitted or
        (result.owner,result.generation,result.context)!=(owner,generation,context) or world.version!=generation):
        return finish('refused','not_current_hypothesis')
    view=result.query_view
    if view is None or not view.complete or view.view_digest!=result.view_digest:
        return finish('refused','missing_closed_view')
    search=result.result.search if hasattr(result.result,'search') else result.result
    if type(search) is not SearchResult or search.epistemic_kind!='hypothesis' or type(search.witness) is not tuple:
        return finish('refused','invalid_relaxed_witness')
    eb=ExtractionBudget(max_work_units=budget,max_candidates=0,max_seeds=16,max_roles=32,
                        max_role_checks=budget,max_lookups=budget,max_rows=budget,max_edges=256,max_nodes=128)
    v=verify_current_view(world,view,eb,owner=owner);vw=v.work_units
    if not v.ok:return finish('refused_or_unresolved','view:'+v.reason)
    ids=search.witness
    if len(ids)>128 or len(set(ids))!=len(ids) or any(type(x) is not str for x in ids):
        return finish('refused','invalid_witness_ids')
    n=len(ids);pairs=n*(n-1)//2
    # Precharge local edge index, each record and pair, degree sum and all
    # possible gap explanations. Keep full accounting conservative and never
    # return a partial gap set as complete.
    need=len(view.edges)+n+3*pairs+n
    if need>budget-vw:return finish('unresolved','gap_audit_budget')
    pw=need
    rows={e.id:e for e in view.edges};facts=[]
    for key in ids:
        e=rows.get(key);f=world.records.get(key)
        if e is None or f is None or f.scope!=context or f.key!=key:
            return finish('refused','foreign_witness_record')
        facts.append(f)
    degree=[0]*n;gaps=[]
    for (i,a),(j,b) in combinations(enumerate(facts),2):
        rel=_pair(a,b,world.schema)
        if rel=='functional_conflict':return finish('refused','hard_conflict_in_hypothesis')
        if rel=='unknown':gaps.append(GapEvidence(rows[a.key],rows[b.key]))
        else:degree[i]+=1;degree[j]+=1
    threshold=max(0,n-intent.k) if intent.purpose=='kplex_hypothesis' else (intent.numerator*(n-1)+intent.denominator-1)//intent.denominator
    if any(d<threshold for d in degree):return finish('refused','relaxed_degree_violation')
    expected={tuple(sorted((g.left.id,g.right.id))) for g in gaps}
    if type(search.missing_pairs) is not tuple or any(type(p) is not tuple or len(p)!=2 or any(type(x) is not str for x in p) for p in search.missing_pairs):
        return finish('refused','invalid_gap_receipt')
    claimed={tuple(sorted(p)) for p in search.missing_pairs}
    if claimed!=expected or len(claimed)!=len(search.missing_pairs):
        return finish('refused','gap_receipt_mismatch')
    if world.version!=generation:return finish('refused','snapshot_changed')
    return finish('hypothesis_gap_complete','current_typed_unknown_pairs_only',gaps,ids)
