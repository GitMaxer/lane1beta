"""Event-addressed interval geometry; source timestamps are not text predictions."""
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class Witness:
    event:str
    source:str
    lo:float
    hi:float
    def __post_init__(self):
        if not self.event or not self.source or not all(math.isfinite(x) for x in (self.lo,self.hi)) or self.lo>self.hi:raise ValueError('invalid witness')

def interval(rows,event):
    group=[r for r in rows if r.event==event];sources={r.source for r in group}
    if len(sources)<2:return 'missing',None
    if len(group)!=len(sources):return 'duplicate',None
    lo=max(r.lo for r in group);hi=min(r.hi for r in group)
    return ('observed',(lo,hi)) if lo<=hi else ('conflict',None)

def relative(rows,event,anchor,tolerance):
    if event==anchor or not math.isfinite(tolerance) or tolerance<=0:raise ValueError('independent event/anchor and positive tolerance')
    a,x=interval(rows,event);b,y=interval(rows,anchor)
    if a!='observed' or b!='observed':return ('conflict' if 'conflict' in (a,b) or 'duplicate' in (a,b) else 'missing'),None,None
    # Interval quotient coordinates relative to the independently observed anchor.
    z=((x[0]-y[1])/tolerance,(x[1]-y[0])/tolerance)
    if z[1]<-1:return 'past',0,z
    if z[0]>1:return 'future',2,z
    if z[0]>=-1 and z[1]<=1:return 'current',1,z
    return 'uncertain',None,z

def transform(rows,offset,scale):
    if not math.isfinite(scale) or scale<=0:raise ValueError('positive scale')
    return tuple(Witness(r.event,r.source,offset+scale*r.lo,offset+scale*r.hi) for r in rows)

def fixture(group,time_state):
    """External simulated instrument observations, not sensed from text.
    The fixture's declared phase determines its actual schedule and wording.
    """
    if time_state is None:return (),group+':event',group+':anchor',1.
    e=group+':event';a=group+':anchor'
    t=(sum(group.encode())%31)+10.;delta=(-7.,0.,9.)[time_state]
    rows=(Witness(a,'clock1',t-.15,t+.15),Witness(a,'clock2',t-.1,t+.2),
          Witness(e,'clock1',t+delta-.2,t+delta+.2),Witness(e,'clock2',t+delta-.1,t+delta+.15))
    return rows,e,a,1.
