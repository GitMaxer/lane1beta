"""V625 bounded active-set content margin maximization on one native row.

For target displacement a>=0 and selected rival displacements b_i>=0 in
opposite directions along the same projected d, require a+b_i>=h_i.
Directional sphere ceilings, fixed outside rival and joint gain are
explicit constraints. For a requested margin solve the min-norm problem
analytically in a (water filling), then bisection maximizes the feasible
margin up to the training margin. No inference-time changes.
"""
from __future__ import annotations
import math
import torch

def directional_limit(w,d,radius,gain):
    w=w.double();d=d.double()
    a=float(d.square().sum());b=float(w@d);gap=radius**2-float(w.square().sum())
    if not math.isfinite(a+b+gap) or a<=1e-12 or gap < -1e-7*max(1.,radius**2):
        raise ValueError("invalid directional cap geometry")
    disc=math.sqrt(max(0.,b*b+a*max(0.,gap)))
    limit=max(0.,max(0.,gap)/(disc+b) if b>0 else (disc-b)/a)
    return min(gain,limit)

def minimum_norm(h,target_cap,rival_caps,outside_h=0.):
    """Minimum squared norm for a,b >=0, a+b_i>=h_i, box ceilings."""
    if len(h)!=len(rival_caps) or not all(math.isfinite(z) for z in (*h,target_cap,*rival_caps,outside_h)):
        raise ValueError("invalid waterfill geometry")
    low=max([0.,outside_h]+[v-c for v,c in zip(h,rival_caps)])
    hi=target_cap
    if low>hi+1e-12:return None
    low=min(low,hi)
    # Derivative(a^2+sum(max(0,h_i-a)^2))/2 = a-sum(max(0,h_i-a)).
    # Sorted breakpoint solution, then clamp to the box interval.
    acc=0.;root=0.
    for i,v in enumerate(sorted((v for v in h if v>0.),reverse=True),start=1):
        if v<=root:break
        acc+=v;root=acc/(i+1)
    a=min(hi,max(low,root));b=[max(0.,v-a) for v in h]
    if any(v>c+1e-11 for v,c in zip(b,rival_caps)):return None
    return a,b,a*a+sum(v*v for v in b)

def maximum_margin(target_score,rival_scores,outside_score,slope,gain,target_cap,rival_caps,margin):
    if (not rival_scores or slope<=0 or gain<=0 or target_cap<0 or any(c<0 for c in rival_caps)
        or not math.isfinite(target_score+slope+gain+target_cap+margin+sum(rival_scores)+sum(rival_caps))
        or outside_score is not None and not math.isfinite(outside_score)):
        raise ValueError("invalid waterfill request")
    strongest=max(rival_scores+([] if outside_score is None else [outside_score]))
    before=target_score-strongest
    if before>=margin:return 0.,[0.]*len(rival_scores),before
    def solve(mu):
        h=[(mu+s-target_score)/slope for s in rival_scores]
        outside_h=0. if outside_score is None else (mu+outside_score-target_score)/slope
        r=minimum_norm(h,target_cap,rival_caps,outside_h)
        if r is None or r[2]>gain**2+1e-12:return None
        return r
    best=solve(margin)
    if best is not None:
        a,b,_=best
        norm=math.hypot(a,*b)
        if norm>gain:
            scale=gain/norm;a*=scale;b=[v*scale for v in b]
        achieved=target_score+slope*a-max([s-slope*v for s,v in zip(rival_scores,b)]+([] if outside_score is None else [outside_score]))
        return a,b,achieved
    lo=before;hi=margin;best=(0.,[0.]*len(rival_scores),0.)
    for _ in range(52):
        mid=(lo+hi)/2
        if mid<=lo or mid>=hi:break
        r=solve(mid)
        if r is None:hi=mid
        else:lo=mid;best=r
    a,b,_=best
    # Guard the numerical gain tolerance without increasing any coefficient.
    norm=math.hypot(a,*b)
    if norm>gain:
        scale=gain/norm;a*=scale;b=[v*scale for v in b]
    achieved=target_score+slope*a-max([s-slope*v for s,v in zip(rival_scores,b)]+([] if outside_score is None else [outside_score]))
    return a,b,achieved

@torch.no_grad()
def multi_plan(weights,scores,target,eos,direction,geometry,anchor_norms,cap,gain,margin,policy,max_rivals=8,guard_limit=None):
    if policy not in ("fixed_k","waterfill") or not 1<=max_rivals<=16:
        raise ValueError("invalid multi-rival protocol")
    s=scores.detach().double();others=s.clone();others[target]=-torch.inf;others[eos]=-torch.inf
    n=min(max_rivals,len(s)-2)
    order=torch.argsort(others,descending=True,stable=True)[:min(n+1,len(s)-2)].tolist()
    tscore=float(s[target]);selected=[c for c in order[:n] if float(s[c])>tscore-margin]
    rivals=[float(s[c]) for c in selected]
    outside=float(s[order[len(selected)]]) if len(order)>len(selected) else None
    slope=geometry["score_slope"];degenerate=geometry["degenerate"]
    before=tscore-float(others.max())
    a=0.;b=[0.]*len(selected);achieved=before;tc=0.;bc=[0.]*len(selected);guard_tightened=0
    if selected and not degenerate:
        tc=directional_limit(weights[:,target],direction,float(anchor_norms[target])*cap,gain)
        bc=[directional_limit(weights[:,c],-direction,float(anchor_norms[c])*cap,gain) for c in selected]
        if guard_limit is not None:
            tc0=tc;bc0=list(bc)
            tc=guard_limit(target,direction,tc)
            bc=[guard_limit(c,-direction,v) for c,v in zip(selected,bc)]
            guard_tightened=int(tc<tc0-1e-10)+sum(x<y-1e-10 for x,y in zip(bc,bc0))
        if policy=="fixed_k":
            # Same cap K and joint requested norm; uniform suppression of the
            # actual violating top K, independent column clips by the owner.
            a=min(gain/math.sqrt(1+len(selected)),max(0.,margin-before)/(2*slope))
            b=[a]*len(selected)
            achieved=tscore+slope*min(a,tc)-max([v-slope*min(z,c) for v,z,c in zip(rivals,b,bc)]+([] if outside is None else [outside]))
        else:
            a,b,achieved=maximum_margin(tscore,rivals,outside,slope,gain,tc,bc,margin)
    if math.hypot(a,*b)>gain+1e-9:raise RuntimeError("joint waterfill gain exceeded")
    return dict(policy=policy,target_step=a,rival_steps={str(c):-v for c,v in zip(selected,b) if v>0},
                selected_rivals=selected,selected_scores=rivals,outside_score=outside,max_rivals=max_rivals,
                target_direction_cap=tc,rival_direction_caps=bc,expected_full_margin=achieved,
                initial_full_margin=before,desired_margin=margin,actual_positive_rivals=sum(v>0 for v in b),
                requested_coeff_norm=math.hypot(a,*b),gain=gain,dynamic_caps_tightened=guard_tightened)
