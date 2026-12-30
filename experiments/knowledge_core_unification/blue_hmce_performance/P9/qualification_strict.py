"""Detached conservative companion to frozen P9 qualification.
Never upgrades a donor NOT_QUALIFIED verdict. Explicitly closes source
target disappearance and incomplete/unrestored comparator evidence gaps.
No raw authority is created; caller must use an independently audited adapter.
"""
from qualification import evaluate,checked_row,digest

def _status(x):
    return "PASS" if x is True else "FAIL" if x is False else "MISSING"

def _bounded(study):
    arms=study.get("arms")
    if type(arms)is not dict or not 1<=len(arms)<=32:raise ValueError("bounded arm inventory")
    direct=study.get("direct_evidence")
    groups=list(arms.values())+([dict(pre=direct.get("pristine",[]),post=direct.get("acquired",[]))] if type(direct)is dict else [])
    for a in groups:
        for name in ("pre","post","old_pre","old_post"):
            rows=a.get(name,[])
            if type(rows)is not list or len(rows)>4096:raise ValueError("bounded panel inventory")
            for r in rows:
                if type(r)is not dict or type(r.get("source"))is not str or not 1<=len(r["source"])<=1024:raise ValueError("exact bounded normalized source row")
                for k in ("expected","decisions","events"):
                    v=r.get(k)
                    if v is not None and (type(v)is not list or len(v)>128):raise ValueError("bounded response inventory")
                exp=r.get("expected")
                if exp is not None and not all(type(t)is int and 0<=t<50257 for t in exp):raise ValueError("exact expected token IDs")
        for name in ("role_pairs","query_pairs","other_pairs"):
            v=a.get(name)
            if v is not None and (type(v)is not list or len(v)>8192):raise ValueError("bounded contrast inventory")

def _joins(rows):
    if not rows:return None
    if any(r.get("join") is None for r in rows):return None
    return all(type(r["join"])is dict and r["join"].get("physical")is True and r["join"].get("score")is True and digest(r["join"].get("audit_sha"))for r in rows)

def _same_cohort(a,b):
    if not a or not b:return None
    aa={r["source"]:(r["split"],r["expected"])for r in a};bb={r["source"]:(r["split"],r["expected"])for r in b}
    return aa==bb

def _prior_targets(a,b):
    old={r["source"]:checked_row(r)for r in a};new={r["source"]:checked_row(r)for r in b}
    required=[r for r in old.values()if r["exact"]is True]
    if not required:return None
    states=[]
    for r in required:
        k=r["source"];v=new.get(k)
        if v is None or v["expected"]is None:
            states.append(None);continue
        states.append(v["expected"]==r["expected"]and v["split"]==r["split"]and v["exact"]is True)
    if False in states:return False
    if None in states:return None
    return True

def _identity(a):
    s=a.get("identity")
    if type(s)is not dict:return None
    pins=("dataset_sha","runtime","start_owner","start_W")
    names=("study","hardware","phase")
    if any(s.get(k)is None for k in (*pins,*names,"seed","start_tick")):return None
    return all(digest(s[k])for k in pins) and all(type(s[k])is str and bool(s[k])for k in names) and all(type(s[k])is int and s[k]>=0 for k in ("seed","start_tick"))

def _target_continuity(pre,post):
    # A supervisor target newly introduced AFTER baseline is not an old gain.
    # It may remain a separate diagnostic, while prior target-bearing sources
    # cannot disappear, change split or become unassessed during promotion.
    if not pre or not post:return None
    b={r["source"]:r for r in post}
    states=[]
    for r in pre:
        if r["expected"]is None:continue
        v=b.get(r["source"])
        if v is None or v["expected"]is None:states.append(None);continue
        states.append(v["expected"]==r["expected"]and v["split"]==r["split"])
    if not states:return None
    if False in states:return False
    if None in states:return None
    return True

def evaluate_strict(study,*,adapter_verified=False):
    """Additional independent gate checks on normalized source receipts.
    Existing original score and scientific negative remain unchanged.
    """
    _bounded(study)
    result=evaluate(study,adapter_verified=adapter_verified)
    for record in result["comparisons"]:
        cand=study["arms"][record["candidate"]];tests=record["tests"]
        direct=study.get("direct_evidence")
        tests["strict/candidate_identity"]=_status(_identity(cand))
        tests["strict/candidate_prior_target_continuity"]=_status(_target_continuity(cand.get("pre",[]),cand.get("post",[])))
        tests["strict/candidate_old_source_cohort"]=_status(_same_cohort(cand.get("old_pre",[]),cand.get("old_post",[])))
        tests["strict/direct_pristine_typed_joins"]=_status(None if direct is None else _joins(direct.get("pristine",[])))
        tests["strict/direct_acquired_typed_joins"]=_status(None if direct is None else _joins(direct.get("acquired",[])))
        tests["strict/direct_source_cohort"]=_status(None if direct is None else _same_cohort(direct.get("pristine",[]),direct.get("acquired",[])))
        tests["strict/candidate_old_targets_and_answers"]=_status(_prior_targets(cand.get("old_pre",[]),cand.get("old_post",[])))
        for phase in ("pre","post","old_pre","old_post"):
            tests["strict/candidate/"+phase+"_typed_joins"]=_status(_joins(cand.get(phase,[])))
        for c in record["controls"]:
            arm=study["arms"][c]
            tests["strict/"+c+"/identity"]=_status(_identity(arm))
            tests["strict/"+c+"/prior_target_continuity"]=_status(_target_continuity(arm.get("pre",[]),arm.get("post",[])))
            tests["strict/"+c+"/complete"]=_status(arm.get("complete"))
            tests["strict/"+c+"/restored"]=_status(arm.get("restored"))
            tests["strict/"+c+"/teacher_authority_absent"]=_status(arm.get("teacher_authority_absent"))
            for phase in ("pre","post","old_pre","old_post"):
                tests["strict/"+c+"/"+phase+"_typed_joins"]=_status(_joins(arm.get(phase,[])))
                tests["strict/"+c+"/"+phase+"_source_cohort"]=_status(_same_cohort(cand.get(phase,[]),arm.get(phase,[])))
        if any(v!="PASS" for v in tests.values()):
            record["verdict"]="NOT_QUALIFIED"
        record["release_permitted"]=False
    result["release_permitted"]=False
    return result
