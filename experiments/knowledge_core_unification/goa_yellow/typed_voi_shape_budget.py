"""Finite shape upper for pinned narrow guarded flat fixture grammar.

Shape authority is internal verified current demand only; no provider value,
raw hidden source, external shape receipt or memory. Ordinal shapes G0..G3
represent mode missing, first body missing, second body missing, full path.
"""
from dataclasses import dataclass
SHAPE_SLOT_EDGE=((2,0),(3,1),(4,2),(4,3))
SHAPE_EXTRACTION=(30,37,43,44)
SHAPE_VERIFY=(55,70,83,88)
SHAPE_REASON=(15,21,27,32)
SHAPE_UNION=(11,16,21,29)
SHAPE_FLAT_WORK=(135,168,198,217)
SHAPE_FLAT_GRANT=(139,173,204,220)
SHAPE_MENU=(11,12,13,9)
SHAPE_GUARD=(10,20,29,34)
GUARD_FIXED=150 # caller pin80, grammar60, declarations2, final8
SHARED_DECLARATION=342
SUBJECT_CHECK=4
FINAL_BATCH=8
EXTERNAL_QUOTE=17
FIXED_ACTION_BASE=GUARD_FIXED+SHARED_DECLARATION+FINAL_BATCH+EXTERNAL_QUOTE #517
PER_SHAPE=tuple(g+f+m+SUBJECT_CHECK for g,f,m in zip(SHAPE_GUARD,SHAPE_FLAT_GRANT,SHAPE_MENU)) #164,209,250,267
FIXED_ACTION_RESERVE=1334
MIN_POST_RESERVE=FIXED_ACTION_BASE-EXTERNAL_QUOTE+3*PER_SHAPE[0]
@dataclass(frozen=True)
class ShapeActionBound:
    candidate_index:int
    shape_upper:tuple[int,...]
    action_grant:int
@dataclass(frozen=True)
class ShapePlan:
    current_shapes:tuple[int,...]
    actions:tuple[ShapeActionBound,...]
    planning_work:int
    max_action_grant:int

def planning_fee(n):
    if type(n) is not int or not 1<=n<=3:raise ValueError('bounded positive candidate inventory')
    return 7+4*n

def plan_current_shape_upper(views,sigs,candidates,positive,m):
    """Private same-call source-derived planner: all views already independently
    checked from actual current HKB. Only ordinal/cardinality/missing membership
    and known grammar; no provider value nor caller-supplied feature authority.
    """
    if len(views)!=3 or len(sigs)!=3 or len(positive)>3 or not positive:raise ValueError('explicit bounded current demand required')
    fee=planning_fee(len(positive));m.pay('bound_features',fee)
    shapes=tuple(SHAPE_SLOT_EDGE.index((len(v.slots),len(v.edges))) for v in views)
    actions=[];used=set()
    for i in positive:
        k=candidates[i][:2];affected=set()
        for j,sig in enumerate(sigs):
            if k in sig:
                if sig[k][1]!='missing' or shapes[j]==3:raise ValueError('candidate_not_current_missing_shape')
                affected.add(j)
        if not affected or affected&used:raise ValueError('distinct_positive_action_demand_mismatch')
        used.update(affected)
        upper=tuple(3 if j in affected else s for j,s in enumerate(shapes))
        reserve=FIXED_ACTION_BASE+sum(PER_SHAPE[s] for s in upper)
        actions.append(ShapeActionBound(i,upper,reserve))
    maxgrant=max(a.action_grant for a in actions)
    # A query has at most one non-head missing demanded slot; distinct
    # positive candidates occupy disjoint nonempty unknown sets. Each other
    # candidate therefore leaves >=1 unaffected unknown query max G2.
    if maxgrant>FIXED_ACTION_BASE+3*PER_SHAPE[3]-(len(positive)-1)*(PER_SHAPE[3]-PER_SHAPE[2]) or maxgrant+fee>FIXED_ACTION_RESERVE:
        raise ValueError('shape_reserve_dominance_contract')
    return ShapePlan(shapes,tuple(actions),fee,maxgrant)
