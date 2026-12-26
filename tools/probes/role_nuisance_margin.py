"""Wave34 train-only nuisance-invariant fixed-feature readout diagnostic.

Requires independently adjudicated equivalent-form pairs, two unambiguous
target columns, disjoint families, and fixed observed eventful decoder inputs.
No native state, causal intervention, model/slot update or inference release.
"""
from __future__ import annotations

import math
import numpy as np

from tools.probes.role_family_margin_hull import role_family_margin_hull


def role_nuisance_margin(train_features, train_labels, train_families, nuisance_pairs,
                         test_features, test_labels, test_families, *,
                         required_margin=.1, column_norm_cap=1., rcond=1e-10,
                         equivalence_declared=False):
    """Fit ideal contrast in a numerical nuisance nullspace on train only.

    nuisance_pairs are indices into train_features, with identical labels
    and family, whose inputs differ only by a proven label-preserving
    transformation. A distinct family must never enter both splits.
    """
    if equivalence_declared is not True:
        raise ValueError("independent semantic equivalence and target adjudication required")
    x=np.asarray(train_features,dtype=np.float64)
    t=np.asarray(test_features,dtype=np.float64)
    y=np.asarray(train_labels);v=np.asarray(test_labels)
    if (x.ndim!=2 or t.ndim!=2 or not x.shape[0] or not x.shape[1] or
            not t.shape[0] or x.shape[1]!=t.shape[1] or x.shape[1]>1024 or
            len(x)>4096 or len(t)>4096 or x.size+t.size>2_000_000 or
            not np.isfinite(x).all() or not np.isfinite(t).all() or
            y.shape!=(len(x),) or v.shape!=(len(t),) or
            y.dtype.kind not in 'iu' or v.dtype.kind not in 'iu' or
            set(y.tolist())!={-1,1} or set(v.tolist())!={-1,1} or
            type(rcond) not in (int,float) or not math.isfinite(rcond) or not 1e-14<=rcond<=1e-3 or
            type(required_margin) not in (int,float) or not math.isfinite(required_margin) or not 0<required_margin<=1e12 or
            type(column_norm_cap) not in (int,float) or not math.isfinite(column_norm_cap) or not 1e-8<=column_norm_cap<=1e4):
        raise ValueError("invalid bounded two-target feature evidence")
    fam=list(train_families);test_fam=list(test_families)
    if (len(fam)!=len(x) or len(test_fam)!=len(t) or
            any(not isinstance(f,str) or not f for f in fam+test_fam) or
            set(fam)&set(test_fam)):
        raise ValueError("explicit document/semantic family-disjoint split required")
    pairs=list(nuisance_pairs)
    if not pairs or len(pairs)>4096:
        raise ValueError("bounded training equivalent-form pairs required")
    seen=set()
    for pair in pairs:
        if (not isinstance(pair,(tuple,list)) or len(pair)!=2 or
                any(type(i) is not int or not 0<=i<len(x) for i in pair)):
            raise ValueError("invalid train-only equivalent-form index")
        i,j=pair
        key=tuple(sorted((i,j)))
        if i==j or key in seen or y[i]!=y[j] or fam[i]!=fam[j]:
            raise ValueError("equivalent-form pair must preserve target and family")
        seen.add(key)
    scale=float(max(np.abs(x).max(),np.abs(t).max()))
    if scale and not 1e-12<=scale<=1e8:
        raise ValueError("feature scale outside explicitly bounded domain")
    # Train-derived scale ONLY ensures test vectors cannot alter the fitted
    # subspace or solver conditioning. The joint scale above just validates.
    train_scale=float(np.abs(x).max()) or 1.
    xn=x/train_scale
    N=np.stack([xn[i]-xn[j] for i,j in pairs])
    _,s,Vh=np.linalg.svd(N,full_matrices=N.shape[0]<N.shape[1])
    threshold=float(s[0]*rcond) if len(s) else 0.
    rank=int((s>threshold).sum())
    basis=Vh[rank:].T
    # Derived solely from training features; no test evidence in optimization.
    projected=x@basis
    unrestricted=role_family_margin_hull(x,y,required_margin=required_margin,
                                          column_norm_cap=column_norm_cap,
                                          unambiguous_targets_declared=True)
    tiny=not projected.size or float(np.abs(projected).max())<1e-12
    if tiny:
        d=np.zeros(x.shape[1])
        constrained=None  # Numerical rank/projection near zero, not a proof.
    else:
        constrained=role_family_margin_hull(projected,y,required_margin=required_margin,
                                             column_norm_cap=column_norm_cap,
                                             unambiguous_targets_declared=True)
        d=basis@np.asarray(constrained['relaxed_column_difference'])
    d0=np.asarray(unrestricted['relaxed_column_difference'])
    def metrics(weight):
        tr=y*(x@weight);te=v*(t@weight)
        shift=N@weight*train_scale
        return dict(train_min_margin=float(tr.min()),test_min_margin=float(te.min()),
                    train_margin_pass=int((tr>=required_margin).sum()),
                    test_margin_pass=int((te>=required_margin).sum()),
                    train_nuisance_abs_max=float(np.abs(shift).max()),
                    column_difference_norm=float(np.linalg.norm(weight)))
    unrestricted_metrics=metrics(d0);constrained_metrics=metrics(d)
    return dict(train_positions=len(x),test_positions=len(t),
                train_family_count=len(set(fam)),test_family_count=len(set(test_fam)),
                nuisance_pairs=len(pairs),feature_dimensions=x.shape[1],
                numerical_nuisance_rank=rank,nullspace_dimension=basis.shape[1],
                relative_rank_threshold=float(rcond),scaled_singular_values=s.tolist(),
                threshold=threshold,unrestricted_train_hull=unrestricted,
                projected_train_hull=constrained,near_zero_projected_geometry=tiny,
                unrestricted_witness_metrics=unrestricted_metrics,
                constrained_witness_metrics=constrained_metrics,
                constrained_witness=d.tolist(),full_vocabulary_verified=False,
                equivalence_verified=False,causal_transfer_claimed=False,release_permitted=False,
                provenance="caller-declared fixed native eventful post-axis features; train-only approximate nuisance subspace")
