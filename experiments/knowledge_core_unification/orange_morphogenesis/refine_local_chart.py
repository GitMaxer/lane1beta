"""M38: explicit source-local precision refinement, atomic all-dependent alias
requalification. Additional independent raw observations, same-effect check,
CAL improvement; new alias FIT/CAL required. Refusal returns original sealed
owner; unrelated aliases and receipts untouched. No automatic policy.
"""
from dataclasses import replace
from functools import lru_cache
import numpy as np
from .local_chart_revision import LocalChartOwner,_aligned_stats,_error
from .revision_intervention import Pair,Axis,_issue
from .intervention_geometry import Observation


@lru_cache(maxsize=32)
def spectral_limit(n,d):
    """Fixed-seed isotropic null calibration by shape, not task labels.
    Empirical 99th percentile is heuristic, not confidence under arbitrary
    correlated noise. Keep original floor and bound computation size.
    """
    if type(n)is not int or type(d)is not int or not 8<=n<=128 or d not in (256,512):raise ValueError('bounded spectral null shape')
    rng=np.random.default_rng(410003+n*1009+d);ratios=[]
    for _ in range(128):
        x=rng.normal(size=(n,d));x-=x.mean(axis=0);ev=np.linalg.eigvalsh(x@x.T)[1:];ratios.append(float(ev[-1])/max(float(np.median(ev[:-1])),1e-18))
    return max(2.2,float(np.quantile(ratios,.99)))


def refine(owner,axis_id,fit,cal,bindings,*,expected_digest,spectral_mode='fixed'):
    if spectral_mode not in ('fixed','size_aware'):raise ValueError('explicit spectral policy')
    if type(owner)is not LocalChartOwner or not owner.current() or owner.digest()!=expected_digest:raise ValueError('trusted current local chart')
    axis=next((a for a in owner.active_axes() if a.identity==axis_id),None)
    if axis is None:raise ValueError('unknown/dead refinement axis')
    deps=tuple(a for a in owner.active_aliases() if a.axis==axis_id);keys={a.key for a in deps}
    fr,cr=tuple(fit),tuple(cal)
    if min(len(fr),len(cr))<8 or type(bindings)is not tuple or len(bindings)!=len(deps) or {k for k,f,c in bindings}!=keys:raise ValueError('complete dependent requalification')
    inv=owner._append(fr+cr,Pair)
    # Check all intended evidence groups before optimization, including groups
    # that would be unused on a failed transaction; no silent overlap.
    raw_groups={g for g,p in inv};alllex=[r for k,f,c in bindings for r in tuple(f)+tuple(c)]
    if any(type(r)is not Observation or len(r.before)!=owner.width for r in alllex) or len({r.group for r in alllex})!=len(alllex) or raw_groups.intersection(r.group for r in alllex):raise ValueError('independent source inventory')
    X=np.asarray([r.delta() for r in fr]);Y=np.asarray([r.delta() for r in cr]);_,s,vt=np.linalg.svd(X,full_matrices=False)
    if s[0]<=.03 or (len(s)>1 and s[0]<=2.5*s[1]):return owner,'geometry_ambiguous'
    fm,ratio,fn=_aligned_stats(X,vt[0]);cm,cratio,cn=_aligned_stats(Y,vt[0]);norm=float(np.linalg.norm(fm));csize=float(np.linalg.norm(cm))
    limits=(2.2,2.2) if spectral_mode=='fixed' else (spectral_limit(len(fr),owner.width),spectral_limit(len(cr),owner.width))
    if norm<=3*np.sqrt(max(fn,1e-18)) or csize<=3*np.sqrt(max(cn,1e-18)) or ratio>limits[0] or cratio>limits[1]:return owner,'geometry_unstable'
    v=fm/norm;before=np.asarray(axis.direction)
    if abs(float(v@before))<.85:return owner,'different_effect'
    err_new=_error(cm,v*float(cm@v),cn);err_old=_error(cm,before*float(cm@before),cn)
    rivals=[_error(cm,np.asarray(a.direction)*float(cm@np.asarray(a.direction)),cn) for a in owner.active_axes() if a.identity!=axis_id]
    if err_new>.12*csize or err_old-err_new<=.01*csize or (rivals and min(rivals)-err_new<=.08*csize):return owner,'no_cal_improvement'
    newaxis=Axis(tuple(map(float,v)),tuple(sorted(r.digest() for r in fr+cr)))
    # Remove old axis from active geometry; old inventory remains historical.
    # Replace all dependent lexical bindings only after independent CAL. The
    # original immutable owner is returned if anything fails.
    staged=_issue(replace(owner,axes=tuple(newaxis if a.identity==axis_id else a for a in owner.axes),aliases=tuple(a for a in owner.aliases if a.axis!=axis_id),inventory=inv,epoch=owner.epoch+1))
    for key,f,c in bindings:
        staged=staged.bind(key,tuple(f),tuple(c),expected_digest=staged.digest());new=next((a for a in staged.active_aliases() if a.key==key),None)
        if new is None or new.axis!=newaxis.identity:return owner,'dependent_requalification_failed'
    return staged,'refined'
