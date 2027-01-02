"""R11: zero-copy viewing of only contiguous currently selected zone runs."""
import numpy as np

def authorized_runs(offsets, selection):
    """Never include a dormant populated zone in a run, even as padding."""
    selection=set(selection); seen=set(); past=0;run=[]
    for z,a,b in offsets:
        if z in seen or a!=past or b<=a:raise ValueError('invalid zone offsets')
        seen.add(z);past=b
        if z in selection:run.append((z,a,b))
        elif run:
            yield tuple(run);run=[]
    if run:yield tuple(run)

def run_weights(run,weights):
    return np.repeat([weights[z] for z,a,b in run],[b-a for z,a,b in run])

def offsets_for(groups):
    off=[];a=0
    for g in groups:
        b=a+len(g.pages);off.append((g.zone,a,b));a=b
    return tuple(off)
