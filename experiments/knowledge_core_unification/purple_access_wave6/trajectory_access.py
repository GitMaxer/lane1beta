"""Detached actual consecutive cell-level trajectory gate, not a predictor."""
from dataclasses import dataclass
import math
from conditional_access import AccessWindow,Decision

@dataclass(frozen=True,slots=True)
class PhysicalFrame:
    owner:object
    tick:int
    cells:tuple
    active:tuple
    spike:tuple
    gap:tuple
    basal:tuple
    def __post_init__(self):
        n=len(self.cells)
        if type(self.tick)is not int or self.tick<0 or type(self.cells)is not tuple or not 1<=n<=65536 or any(type(i)is not int or i<0 for i in self.cells)or len(set(self.cells))!=n:raise ValueError('invalid physical cell identity')
        if any(type(x)is not tuple or len(x)!=n for x in (self.active,self.spike,self.gap,self.basal)):raise ValueError('incomplete physical frame')
        if any(type(x)is not bool for x in (*self.active,*self.spike)):raise ValueError('invalid physical active/spike fields')
        if any(type(x)is not float or not math.isfinite(x) for x in (*self.gap,*self.basal)):raise ValueError('finite native comparator required')

def progress(a,b):
    """Same actual cells, contiguous frames; no aggregate argmax switching."""
    if a.owner is not b.owner or b.tick!=a.tick+1 or a.cells!=b.cells:raise RuntimeError('unbound consecutive actual cell frames')
    return sum(x and y and g2>g1 and d2>d1 for x,y,g1,g2,d1,d2 in zip(a.active,b.active,a.gap,b.gap,a.basal,b.basal))

class TrajectoryWindow(AccessWindow):
    def __init__(self,*args):super().__init__(*args);self.frames=[];self.progress_counts=[]
    def next(self,owner,permit,clock):
        d=super().next(owner,permit,clock)
        if d.cap==4:
            count=progress(*self.frames[-2:])if len(self.frames)>=2 else 0
            if count==0:
                self.pending=Decision(d.tick,20,'NO_CONSECUTIVE_POSITIVE_MEASURED_TRAJECTORY')
            else:self.pending=Decision(d.tick,4,'CURRENT_SILENT_POSITIVE_MEASURED_TRAJECTORY')
            self.progress_counts.append(count)
        return self.pending
    def record_frame(self,decision,frame):
        if type(frame)is not PhysicalFrame or frame.owner is not self.owner or frame.tick!=self.clock+1:raise RuntimeError('unbound actual cell frame')
        if self.frames:
            old=self.frames[-1]
            if old.cells!=frame.cells or old.tick+1!=frame.tick:raise RuntimeError('cell inventory or clock drift')
        self.record(decision,frame.tick,sum(x and y for x,y in zip(frame.active,frame.spike)))
        self.frames.append(frame)
        if len(self.frames)>2:self.frames.pop(0)
