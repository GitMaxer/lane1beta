"""Family-balanced signed directional consistency; detached diagnostics only."""
from __future__ import annotations
import itertools
import numpy as np

_MAX_WIDTH=50257
_MAX_ABS=1e12


def _vector(x):
    """Bounded finite real coordinates; reject casts that erase complex evidence."""
    v=np.asarray(x)
    if v.ndim!=1 or not 1<=v.size<=_MAX_WIDTH or v.dtype.kind not in 'iuf':
        raise ValueError('Require bounded real stage vector')
    v=v.astype(np.float64,copy=False)
    if not np.isfinite(v).all() or np.max(np.abs(v))>_MAX_ABS:
        raise ValueError('Stage coordinates exceed finite diagnostic domain')
    return v


def difference(stop,go):
    if stop is None or go is None:return None
    a,b=_vector(stop),_vector(go)
    if a.shape!=b.shape:
        raise ValueError('Require actual finite same-coordinate pair')
    return _vector(a-b)


def _unit(x):
    if x is None:return None
    x=_vector(x)
    n=float(np.linalg.norm(x))
    return x/n if n>1e-12 else None


def coherence(rows,stage,*,train_group='train'):
    """Train-family means of signed *unit* differences, equal family weight.

    Zero and missing differences never become a positive direction. Direction
    is fitted solely on training family averages; leave-family-out excludes
    every form of the evaluated family. Fresh never contributes to fit.
    """
    if not isinstance(rows,(list,tuple)) or not rows or len(rows)>128:
        raise ValueError('Unique bounded pair rows required')
    if not isinstance(stage,str) or not stage or not isinstance(train_group,str) or not train_group:
        raise ValueError('Exact stage and train group required')
    for r in rows:
        if (not isinstance(r,dict) or not isinstance(r.get('stages'),dict)
            or any(not isinstance(r.get(k),str) or not r[k] for k in ('pair_id','family_id','group'))):
            raise ValueError('Require explicit pair/family/group identities and observed stages')
    if len({r['pair_id'] for r in rows})!=len(rows):raise ValueError('Unique bounded pair rows required')
    train=[r for r in rows if r['group']==train_group];test=[r for r in rows if r['group']!=train_group]
    fs={r['family_id'] for r in train}
    if not fs or fs&{r['family_id'] for r in test}:raise ValueError('Train and heldout family overlap')
    ds={r['pair_id']:(None if r['stages'].get(stage) is None else _vector(r['stages'][stage]))
        for r in rows}
    dims={len(x) for x in ds.values() if x is not None}
    if len(dims)>1:raise ValueError('Incompatible stage coordinate width')
    units={k:_unit(v) for k,v in ds.items()}
    means={}
    for fam in sorted(fs):
        us=[units[r['pair_id']] for r in train if r['family_id']==fam and units[r['pair_id']] is not None]
        if us:means[fam]=np.mean(us,axis=0)
    def fit(exclude=None):
        ms=[v for f,v in means.items() if f!=exclude]
        if not ms:return None,None,len(ms)
        v=np.mean(ms,axis=0);n=float(np.linalg.norm(v))
        return _unit(v),n,len(ms)
    full,resultant,coverage=fit()
    def factor(exclude=None):
        ms=[v for f,v in means.items() if f!=exclude]
        if not ms:return None,[],None
        matrix=np.stack(ms);_,singular,vt=np.linalg.svd(matrix,full_matrices=False)
        energy=singular*singular;total=float(energy.sum())
        if total<=1e-24:return None,singular.tolist(),None
        fraction=float(energy[0]/total)
        # A leading degenerate singular subspace has no uniquely identified
        # axis; also abstain when train mean cannot orient the sign.
        if len(singular)>1 and singular[0]-singular[1]<=1e-10*max(1.,singular[0]):
            return None,singular.tolist(),fraction
        axis=vt[0];sign=float(axis@matrix.mean(axis=0))
        return (axis if sign>0 else -axis) if abs(sign)>1e-12 else None,singular.tolist(),fraction
    top,singular,energy_fraction=factor()
    # Enumerate signed family flips (bounded exact descriptive control) rather
    # than treating individual forms as independent or claiming a p-value.
    sign_control=None
    if 1<=len(means)<=12:
        ms=np.stack(list(means.values()))
        null=[float(np.linalg.norm((ms*np.asarray(signs)[:,None]).mean(axis=0)))
              for signs in itertools.product((-1.,1.),repeat=len(ms))]
        sign_control=dict(patterns=len(null),mean_resultant=float(np.mean(null)),
                          tail_ge_observed=sum(v>=resultant-1e-12 for v in null),descriptive_not_p_value=True)
    records=[]
    for r in rows:
        k=r['pair_id'];d=ds[k];u=units[k];held=r['group']!=train_group
        exclude=None if held else r['family_id']
        direction,R,n=fit(exclude);axis,_,_=factor(exclude)
        if direction is not None and u is not None:
            cosine=float(u@direction);raw=float(np.asarray(d)@direction)
        else:cosine=raw=None
        factor_cosine=float(u@axis) if axis is not None and u is not None else None
        records.append(dict(pair_id=k,family_id=r['family_id'],group=r['group'],
            stage_available=d is not None,nonzero_direction=u is not None,norm=float(np.linalg.norm(d)) if d is not None else None,
            exact_zero=bool(np.all(np.asarray(d)==0)) if d is not None else None,
            fit_families=n,fit_resultant=R,cosine=cosine,raw_projection=raw,positive=cosine>1e-12 if cosine is not None else None,
            factor_cosine=factor_cosine,factor_positive=factor_cosine>1e-12 if factor_cosine is not None else None,leave_family_out=not held))
    out={}
    for group in sorted({r['group'] for r in records}):
        rr=[r for r in records if r['group']==group];scored=[r for r in rr if r['cosine'] is not None]
        fac=[r for r in rr if r['factor_cosine'] is not None]
        out[group]=dict(factor_scored=len(fac),factor_positive=sum(r['factor_positive'] is True for r in rr),
                        factor_mean_cosine=float(np.mean([r['factor_cosine'] for r in fac])) if fac else None,total=len(rr),observed=sum(r['stage_available'] for r in rr),nonzero=sum(r['nonzero_direction'] for r in rr),
                        scored=len(scored),positive=sum(r['positive'] is True for r in rr),
                        mean_cosine=float(np.mean([r['cosine'] for r in scored])) if scored else None,
                        mean_raw_projection=float(np.mean([r['raw_projection'] for r in scored])) if scored else None)
    names=sorted(means);axes={f:_unit(means[f]) for f in names}
    return dict(stage=stage,train_families=len(fs),covered_train_families=coverage,resultant=resultant,
                fit_direction=full.tolist() if full is not None else None,sign_flip_control=sign_control,
                factor=dict(singular_values=singular,top_energy_fraction=energy_fraction,oriented_top_axis=top.tolist() if top is not None else None),
                train_family_names=names,family_mean_norms=[float(np.linalg.norm(means[f])) for f in names],
                signed_family_cosines=[[float(axes[a]@axes[b]) if axes[a] is not None and axes[b] is not None else None for b in names] for a in names],
                groups=out,rows=records,diagnostic_not_decoder=True)
