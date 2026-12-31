"""M63 frozen child candidate confirmation on an additional independent
physical cohort. No model selection, no held labels, no refit.
"""
import numpy as np
from .cue_grounded_refinement import relmse
from .latent_physical_domains import nearest
def confirm(parent,child,cue,effect):
    if child is None:return None,dict(admitted=False,reason='no_candidate')
    q,z=np.asarray(cue,float),np.asarray(effect,float);p=np.asarray(parent,float)
    if q.ndim!=2 or z.ndim!=2 or len(q)!=len(z) or z.shape[1]!=len(p) or q.shape[1]!=np.asarray(child['centers']).shape[1] or not np.isfinite(q).all() or not np.isfinite(z).all():raise ValueError('independent finite physical confirmation')
    if not len(q):return None,dict(admitted=False,reason='no_confirmation')
    g=nearest(q,child['centers']);k=child['k'];counts=np.bincount(g,minlength=k)
    if min(counts)<2:return None,dict(admitted=False,reason='insufficient_child_support',counts=counts.tolist())
    fields=child['fields'];base=relmse(p,z);errors=relmse(fields[g],z);metric=np.stack([relmse(v,z) for v in fields],axis=1);match=float(np.mean(metric.argmin(1)==g));ratio=float(errors.mean())/max(float(base.mean()),1e-12)
    per=[float(errors[g==i].mean())/max(float(base[g==i].mean()),1e-12) for i in range(k)]
    ok=bool(base.mean()>1e-12 and ratio<=.90 and match>=.60 and max(per)<=1.05)
    return child if ok else None,dict(admitted=ok,reason='passed' if ok else 'physical_confirmation_failed',counts=counts.tolist(),ratio=ratio,physical_agreement=match,per_child_ratio=per)
