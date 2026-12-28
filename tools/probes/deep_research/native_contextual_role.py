"""Input-only contextual role localization via invariant anchor alignment.

No filler vocabulary, token shape rules, target symbols or output IDs are
used in open-role inference. Exact sensory-vector identities become anchors
only where all examples of a training form agree; one variable site is
required. Dynamic monotone near-context scoring permits insertions/deletions.
Ambiguous and unsupported cases decline relocation, never select an answer.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
from ziwago.cognition.language.query_preparation import _unit_np

def _fingerprints(vectors):
    x=np.asarray(vectors)
    if x.ndim!=2 or x.shape[1]!=64 or not len(x) or len(x)>128 or not np.isfinite(x).all():
        raise ValueError("bounded finite sensory sequence required")
    # Canonical float32, as emitted by the actual VSA source.
    return tuple(hashlib.sha256(np.asarray(v,dtype="<f4").tobytes()).hexdigest() for v in x)

@dataclass(frozen=True)
class AnchorForm:
    left:tuple[str,...]   # nearest first
    right:tuple[str,...]  # nearest first

@dataclass(frozen=True)
class RoleAnchorMap:
    forms:tuple[AnchorForm,...]
    reference_slot:int
    training_form_count:int
    training_filler_count:int
    radius:int=5

def fit_role_anchors(forms,reference_slot,*,radius=5):
    """Learn invariant ordered anchors from multiple input-only contrast sets."""
    if type(radius) is not int or not 1<=radius<=8 or type(reference_slot) is not int or reference_slot<0:
        raise ValueError("invalid bounded role configuration")
    if type(forms) not in (tuple,list) or not 1<=len(forms)<=16:
        raise ValueError("input form budget")
    fitted=[];shared=None
    for form in forms:
        if len(form)<3 or len(form)>64:raise ValueError("need a contrast set")
        seq=tuple(_fingerprints(v) for v in form)
        if len({len(v) for v in seq})!=1:raise ValueError("unaligned training form")
        varying=[i for i,col in enumerate(zip(*seq,strict=True)) if len(set(col))>1]
        if len(varying)!=1:raise ValueError("exactly one independently varied role in each form")
        slot=varying[0];keys=tuple(v[slot] for v in seq)
        if len(set(keys))!=len(keys):raise ValueError("distinct training role contrasts required")
        if shared is None:shared=keys
        if shared!=keys:raise ValueError("paired role contrasts must agree across input views")
        l=tuple(reversed(seq[0][max(0,slot-radius):slot]))
        r=tuple(seq[0][slot+1:slot+1+radius])
        if not l or not r:raise ValueError("two-sided role context required in every calibration form")
        fitted.append(AnchorForm(l,r))
    return RoleAnchorMap(tuple(fitted),reference_slot,len(fitted),len(shared),radius)

def _side_score(template,observed):
    # Weighted LCS over near-to-far anchors. A match close to the role on
    # BOTH sides earns the highest score. Normalized by template mass.
    n,m=len(template),len(observed)
    if not n or not m:return 0.,False,0
    dp=np.zeros((n+1,m+1),dtype=np.float64)
    for i in range(1,n+1):
        for j in range(1,m+1):
            v=max(dp[i-1,j],dp[i,j-1])
            if template[i-1]==observed[j-1]:
                v=max(v,dp[i-1,j-1]+2./(i+j))
            dp[i,j]=v
    mass=sum(1./i for i in range(1,n+1))
    # Nearest marker match is separate from LCS; prevents a single far word
    # on either side from pretending to bracket an unknown filler.
    near=any(x==y for x in template[:2] for y in observed[:2])
    return float(dp[n,m]/mass),near,int(template[0]==observed[0])

def locate_role(vectors,model,*,min_score=.30,min_gap=.08):
    if type(model) is not RoleAnchorMap or not 0<min_score<1 or not 0<min_gap<1:
        raise ValueError("invalid anchor model or confidence thresholds")
    tokens=_fingerprints(vectors);rows=[]
    for j in range(1,len(tokens)-1):
        left=tuple(reversed(tokens[max(0,j-model.radius):j]))
        right=tokens[j+1:j+1+model.radius]
        matches=[]
        for i,form in enumerate(model.forms):
            l,ln,la=_side_score(form.left,left);r,rn,ra=_side_score(form.right,right)
            # Guard: evidence from both sides in same observed form, with
            # one direct neighbor. No score based on the candidate itself.
            if ln and rn and (la or ra) and l>0 and r>0:
                value=.5*(l+r)
                matches.append((value,la+ra,i,l,r))
        if matches:
            value,adj,i,l,r=max(matches,key=lambda z:(z[0],z[1],-z[2]))
            if value>=min_score:rows.append(dict(position=j,score=value,adjacent_anchors=adj,form=i,left=l,right=r))
    rows.sort(key=lambda r:(-r["score"],-r["adjacent_anchors"],r["position"]))
    if not rows:return None,dict(status="missing",candidates=[])
    if len(rows)>1 and (rows[0]["score"]-rows[1]["score"]<min_gap or
         sum(r["adjacent_anchors"]==2 for r in rows)>1):
        return None,dict(status="ambiguous",candidates=rows)
    return rows[0]["position"],dict(status="unique",observed_position=rows[0]["position"],candidates=rows)

def contextual_role_phase(vectors,phase,model):
    j,receipt=locate_role(vectors,model)
    if j is None:return None,receipt
    slot=model.reference_slot
    center=phase["center"].detach().cpu().numpy();rms=phase["rms"].detach().cpu().numpy()
    if not 0<=slot<len(rms) or rms[slot]<=0:raise ValueError("role calibration mismatch")
    residual=np.zeros_like(center);residual[slot]=(_unit_np(np.asarray(vectors)[j])-center[slot])*rms[slot]
    return (residual,j-slot),receipt

def locate_role_crossform(vectors,model,*,min_gap=.08):
    """Conservative compositional anchor rule across paired training forms.

    Combine left/right observations from *different* independently paired
    frames only when both directly bracket the same unknown input. No filler
    score enters. Multiple bracketing candidates refuse rather than rank.
    """
    if type(model) is not RoleAnchorMap or not 0<min_gap<1:raise ValueError("invalid contextual map")
    tokens=_fingerprints(vectors);rows=[]
    for j in range(1,len(tokens)-1):
        left=tuple(reversed(tokens[max(0,j-model.radius):j]))
        right=tokens[j+1:j+1+model.radius]
        ls=[(_side_score(f.left,left)[0],i) for i,f in enumerate(model.forms) if f.left[0]==left[0]]
        rs=[(_side_score(f.right,right)[0],i) for i,f in enumerate(model.forms) if f.right[0]==right[0]]
        if ls and rs:
            l,li=max(ls);r,ri=max(rs)
            rows.append(dict(position=j,score=.5*(l+r),left_form=li,right_form=ri,left=l,right=r))
    rows.sort(key=lambda r:(-r["score"],r["position"]))
    if not rows:return None,dict(status="missing",candidates=[])
    if len(rows)>1:return None,dict(status="ambiguous",candidates=rows)
    return rows[0]["position"],dict(status="unique",observed_position=rows[0]["position"],candidates=rows)

def crossform_role_phase(vectors,phase,model):
    j,receipt=locate_role_crossform(vectors,model)
    if j is None:return None,receipt
    slot=model.reference_slot
    center=phase["center"].detach().cpu().numpy();rms=phase["rms"].detach().cpu().numpy()
    if not 0<=slot<len(rms) or rms[slot]<=0:raise ValueError("role calibration mismatch")
    residual=np.zeros_like(center);residual[slot]=(_unit_np(np.asarray(vectors)[j])-center[slot])*rms[slot]
    return (residual,j-slot),receipt

def locate_role_span_crossform(vectors,model,*,max_span=4):
    """Bounded complete sensory span bracketed by learned direct markers.

    A span may contain multiple previously unobserved vectors. Do not bridge
    another trained boundary marker or choose among multiple bracketed spans.
    This is syntax/localization, not mapping a textual value to a fact.
    """
    if type(model) is not RoleAnchorMap or type(max_span) is not int or not 1<=max_span<=8:
        raise ValueError("invalid span localization budget")
    tokens=_fingerprints(vectors);rows=[]
    left_markers={f.left[0] for f in model.forms};right_markers={f.right[0] for f in model.forms}
    all_markers=left_markers|right_markers
    for start in range(1,len(tokens)-1):
        if tokens[start-1] not in left_markers:continue
        for stop in range(start+1,min(len(tokens),start+max_span+1)):
            if tokens[stop] not in right_markers:continue
            if any(t in all_markers for t in tokens[start:stop]):continue
            rows.append(dict(start=start,stop=stop,length=stop-start))
    if len(rows)!=1:return None,dict(status="missing" if not rows else "ambiguous",candidates=rows)
    r=rows[0];return (r["start"],r["stop"]),dict(status="unique",span=[r["start"],r["stop"]],candidates=rows)
