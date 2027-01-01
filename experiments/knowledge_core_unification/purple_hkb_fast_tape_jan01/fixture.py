"""Fresh calibration fixture and actual typed source operations."""
from dataclasses import replace
import itertools,numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,Sample,SCHEMA,FEATURES,INITIAL
from ..purple_hkb_deep_law_jan01.models import SHAPE
from .gate import Write
EXTRA_IDS=tuple(f"extra-fit-{i}"for i in range(4))
LEAK_IDS=tuple(f"extra-cal-{i}"for i in range(4))
def fresh(seed):
    w=World(seed)
    anchors=list(w.calibration._anchors)+list(EXTRA_IDS)+list(LEAK_IDS)
    w.calibration=KnowledgeBody(w.calibration._owner.namespace,anchors,SCHEMA,deep_limit=2048)
    w.initial()
    return w

def ops(samples,which=(0,1,2),group=None):
    out=[]
    for s in samples:
        for j,p in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
            if j not in which:continue
            for grp in ("red","blue"):
                prefix=group if group is not None else ("fit"if s.partition=="fit"else"cal")
                out.append(Write(paired(f"{s.tag}-event-{j}",prefix+"-"+grp,s.partition,s.ids[j],p,s.ids[j+1],
                                        s.states[j],s.states[j+1],place=("lab",s.context,s.time-2+j)),None))
    return out

def extra(w):
    used={s.cell for s in w.fit+w.cal+w.held}
    cell=next(c for c in itertools.product(*[range(n)for n in SHAPE])if c not in used)
    f=FEATURES[0];p=np.array([.62,.26,.12]);a=w.oracle(cell);q=(1-a)*p+a*np.roll(p,1)
    states=({f:(.15,.70,.15)},{f:(.2,.3,.5)},{f:tuple(p)},{f:tuple(q)})
    return Sample(cell,EXTRA_IDS,f"ctx-{cell[1]}",280+cell[0],"fit",states,"extra-fit")

def duplicate(w):
    s=w.fit[0]
    return Sample(s.cell,LEAK_IDS,s.context,340+s.cell[0],"validate",s.states,"extra-cal")

def revision(s,rev,prior,alpha,restore=False,place=None):
    states=dict(s.states[3])
    if not restore:
        f=FEATURES[0];p=np.array(s.states[2][f]);states[f]=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)))
    location=place or("lab",s.context,s.time)
    return [Write(paired(s.tag+"-event-2","fit-"+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],states,
                         place=location,revision=rev),prior)for grp in ("red","blue")]
