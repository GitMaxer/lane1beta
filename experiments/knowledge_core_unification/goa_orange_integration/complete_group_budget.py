"""Source-only selection of whole independent calibration groups, paid label budget."""
from dataclasses import dataclass,field
import numpy as np

@dataclass(frozen=True)
class CompleteGroupSelection:
    actor_groups:tuple
    row_indices:tuple
    budget:int
    label_rows:int
    source_rows_considered:int
    selection:str
    execution_permitted:bool=field(default=False,init=False)

def select_complete_groups(x,g,*,budget,method='smallest'):
    x=np.asarray(x,dtype=np.float64);g=np.asarray(g)
    if x.ndim!=2 or len(x)!=len(g)or g.ndim!=1 or not 1<=len(x)<=4096 or not 1<=x.shape[1]<=256 or not np.isfinite(x).all()or type(budget)is not int or not 0<=budget<=len(x)or method not in ('smallest','farthest'):
        raise ValueError('bounded full-group source inventory')
    actors=tuple(sorted(set(map(int,g))))
    if any(type(v)not in (np.int64,np.int32,np.int16,np.int8,int)for v in g):
        raise ValueError('explicit integer actor group')
    ids={a:np.flatnonzero(g==a)for a in actors}
    means={a:x[ids[a]].mean(0)for a in actors}
    origin=np.stack(tuple(means.values())).mean(0)
    selected=[];remaining=budget
    while True:
        candidates=[a for a in actors if a not in selected and len(ids[a])<=remaining]
        if not candidates:break
        if method=='smallest':key=min(candidates,key=lambda a:(len(ids[a]),a))
        else:
            def distance(a):
                return min(float(np.sum((means[a]-means[b])**2))for b in selected)if selected else float(np.sum((means[a]-origin)**2))
            key=max(candidates,key=lambda a:(distance(a),-a))
        selected.append(key);remaining-=len(ids[key])
    rows=tuple(sorted(int(i)for a in selected for i in ids[a]))
    return CompleteGroupSelection(tuple(selected),rows,budget,len(rows),len(x),method)
