"""Opt-in detached GOA semantic intent qualification; no execution or inference authority."""
from dataclasses import dataclass,replace
from typing import Optional
from collections import Counter

@dataclass(frozen=True)
class Spec:
    task:str;family:str;output:str;restriction:str="not_applicable";requires:tuple[str,...]=()
COMMON=("source_current","scope_current","budget")
TYPED=COMMON+("typed_roles","subject","role_sequence")
PATTERN=COMMON+("typed_pattern","finite_domains","separator")
GROUP=COMMON+("typed_compatibility","finite_candidates")
SPECS=(
 Spec("lookup","typed","observed_slot",requires=TYPED),
 Spec("path","typed","fixed_path",requires=TYPED),
 Spec("count","pattern","count",requires=PATTERN),
 Spec("blocks","pattern","blocks",requires=PATTERN+("block_limits",)),
 Spec("selected","pattern","selected",requires=PATTERN+("selected_inventory",)),
 Spec("all","pattern","all",requires=PATTERN+("block_limits","assignment_limit")),
 Spec("clique","group","strict_group",requires=GROUP),
 Spec("plex2","group","hypothetical_group","local_unknown_degree",GROUP),
 Spec("quasi80","group","hypothetical_group","global_unknown_density",GROUP),
 Spec("rank","candidate","ranking",requires=COMMON+("finite_candidates","chart_current","identity_crosswalk")),
 Spec("observe","candidate","acquisition",requires=GROUP+("sensor_current","source_root_policy")),
)
BY_TASK={s.task:s for s in SPECS}
FIELDS=("family","output","restriction")
ALL_REQ=frozenset(v for s in SPECS for v in s.requires)
@dataclass(frozen=True)
class PartialIntent:
    tag:Optional[str]=None
    family:Optional[str]=None
    output:Optional[str]=None
    restriction:Optional[str]=None
    role_arity:Optional[int]=None
    symmetric_nonfunctional:Optional[bool]=None
    # Fields validated by caller; availability alone never means requested purpose.
    available:frozenset[str]=frozenset()
    invalid:frozenset[str]=frozenset()
@dataclass(frozen=True)
class Decision:
    status:str
    task:Optional[str]
    candidates:tuple[str,...]
    field:Optional[str]=None
    choices:tuple[str,...]=()
    reason:str=""
    comparisons:int=0
    execution_permitted:bool=False
    authority_write_permitted:bool=False

def qualify(q:PartialIntent)->Decision:
    work=0
    def answer(status,task=None,candidates=(),field=None,choices=(),reason=""):
        return Decision(status,task,tuple(candidates),field,tuple(choices),reason,work)
    if not isinstance(q,PartialIntent):return answer("refused",reason="invalid_request")
    if type(q.available)is not frozenset or type(q.invalid)is not frozenset or not q.available<=ALL_REQ or not q.invalid<=ALL_REQ or q.available&q.invalid:return answer("refused",reason="invalid_field_inventory")
    if q.role_arity is not None and (type(q.role_arity)is not int or q.role_arity<1):return answer("refused",reason="invalid_role_arity")
    if q.symmetric_nonfunctional is not None and type(q.symmetric_nonfunctional)is not bool:return answer("refused",reason="invalid_compatibility_flag")
    if q.tag is not None and (type(q.tag)is not str or q.tag not in BY_TASK):return answer("refused",reason="unknown_explicit_tag")
    if any(getattr(q,k)is not None and type(getattr(q,k))is not str for k in FIELDS):return answer("refused",reason="malformed_semantic_field")
    if any(v in q.invalid for v in ("source_current","scope_current")):return answer("refused",reason="stale_or_wrong_scope")
    candidates=[]
    for s in SPECS:
        work+=1
        if q.tag is not None and q.tag!=s.task:continue
        if any(getattr(q,k)is not None and getattr(q,k)!=getattr(s,k) for k in FIELDS):continue
        if s.task=="lookup" and q.role_arity is not None and q.role_arity!=1:continue
        if s.task in ("clique","plex2","quasi80","observe") and q.symmetric_nonfunctional is False:continue
        # Invalid prerequisite does not silently eliminate a requested semantic option;
        # it is refused once that exact semantic intent is explicit.
        candidates.append(s)
    names=tuple(s.task for s in candidates)
    if not candidates:return answer("refused",reason="contradictory_semantics")
    if len(candidates)>1:
        # Ask only one missing semantic field, minimizing largest residual partition.
        choices=[]
        for k in FIELDS:
            if getattr(q,k)is not None:continue
            groups=Counter(getattr(s,k)for s in candidates);work+=len(candidates)
            if len(groups)>1:choices.append((max(groups.values()),-len(groups),FIELDS.index(k),k,tuple(sorted(groups))))
        if not choices:return answer("clarify",candidates=names,field="tag",choices=names,reason="ambiguous_semantics")
        _,_,_,k,opts=min(choices)
        return answer("clarify",candidates=names,field=k,choices=opts,reason="ambiguous_semantics")
    s=candidates[0];work+=len(s.requires)
    bad=tuple(v for v in s.requires if v in q.invalid)
    if bad:return answer("refused",s.task,names,reason="invalid_prerequisite:"+bad[0])
    # Structural fields are not mere availability labels.
    if s.family=="typed" and q.role_arity is None:return answer("clarify",s.task,names,"role_arity",reason="missing_structural_field")
    if s.task in ("clique","plex2","quasi80","observe") and q.symmetric_nonfunctional is None:return answer("clarify",s.task,names,"symmetric_nonfunctional",reason="missing_structural_field")
    missing=tuple(v for v in s.requires if v not in q.available)
    if missing:return answer("clarify",s.task,names,"available:"+missing[0],reason="missing_prerequisite")
    return answer("qualified",s.task,names,reason="exact_requested_semantics_only")

def provide(q,d,task):
    """Fixture-only simulated answer of user with known requested semantic objective.
    Never used to infer objective; caller explicitly supplies task answer."""
    s=BY_TASK[task];k=d.field
    if k in FIELDS:return replace(q,**{k:getattr(s,k)})
    if k=="tag":return replace(q,tag=task)
    if k=="role_arity":return replace(q,role_arity=1 if task=="lookup"else 3)
    if k=="symmetric_nonfunctional":return replace(q,symmetric_nonfunctional=True)
    if k and k.startswith("available:"):return replace(q,available=q.available|{k.split(":",1)[1]})
    raise ValueError("no valid clarification")
