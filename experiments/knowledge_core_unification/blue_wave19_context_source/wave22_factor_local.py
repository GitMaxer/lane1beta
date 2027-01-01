"""Exact isolated-factor conditional read, avoids unrelated floating summation.
Valid for an ordered junction factor with separator wholly conditioned;
later factors marginalize to 1, earlier factors depend only on fixed cue.
No general graph shortcut.
"""
import numpy as np
from ..blue_wave18_ca3_source_gate.gate import require
from ..blue_wave17_junction.junction import _validate
def posterior(owner,model,axes,cue,context,*,diagnostic=False):
    require(model.current(owner) and (model.qualified[context] or diagnostic is True),'current qualified source model (explicit diagnostic only)')
    ids=tuple(model.facets.index(v)for v in axes);target=ids[2];known={ids[0]:cue[0],ids[1]:cue[1]}
    factors=model.charts[context]
    topology=tuple((f.axes,f.separator)for f in factors)
    require(topology==model.topology,'actual chart topology');_validate(topology,len(model.facets))
    match=[f for f in factors if set(f.axes)==set(ids)and set(f.separator)<=set(known)and target not in f.separator]
    require(len(match)==1,'conditional factor separator must be fully observed')
    f=match[0];ix=tuple(known.get(i,slice(None))for i in f.axes)
    require(f.support[ix].sum()>0,'actual source support required')
    # Normalize only the queried local count slice. The usual full joint
    # normalization then conditional normalization introduces an irrelevant
    # denominator and can perturb bits under an unrelated new observation.
    require(f.mode=='local','no implicit pooling in isolated locality contract')
    p=np.asarray(f.support[ix],float)+1/float(f.support.size)
    require(p.shape==(3,)and p.sum()>0 and np.isfinite(p).all(),'finite local conditional')
    return p/p.sum()
