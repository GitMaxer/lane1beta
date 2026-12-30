"""Detached distinction between observed source-anchor prep and separate motor phase."""
from dataclasses import dataclass
from conditional_access import AccessWindow,Decision,SourcePermit
from trajectory_access import PhysicalFrame

@dataclass(frozen=True,slots=True)
class PrepReceipt:
    phase:str
    permit:SourcePermit|None
    frame:PhysicalFrame
    def __post_init__(self):
        if type(self.frame)is not PhysicalFrame or self.phase not in ('SOURCE_ANCHOR','MOTOR'):raise ValueError('invalid native preparation type')
        if self.phase=='SOURCE_ANCHOR':
            if self.permit is not None and (type(self.permit)is not SourcePermit or self.permit.owner is not self.frame.owner):raise ValueError('foreign source prep')
        elif self.permit is not None:raise ValueError('motor phase is not source authority')

class EarlyWindow(AccessWindow):
    """Positive early cap control independent of observed preparation evidence."""
    def next(self,owner,permit,clock):
        d=super().next(owner,permit,clock)
        if not self.refused and self.events==0:self.pending=Decision(d.tick,4,'CURRENT_OBSERVED_EDGE_EARLY_CONTROL')
        return self.pending

class PreanchorWindow(AccessWindow):
    """Cap4 before decoder's first tick only on actual eventless *source* prep.

    This is auxiliary physical access evidence, not factual or motor competence.
    Caller must authenticate real prep phase/clock and source authority; cannot
    infer selected source anchor from geometry, motor or output.
    """
    def __init__(self,owner,permit,clock,current,anchor,motor):
        super().__init__(owner,permit,clock,current)
        self.prepared=False
        if anchor is None or motor is None:return
        if type(anchor)is not PrepReceipt or type(motor)is not PrepReceipt:raise ValueError('typed prep receipts required')
        a,b=anchor.frame,motor.frame
        if anchor.phase!='SOURCE_ANCHOR' or motor.phase!='MOTOR' or anchor.permit is not permit or motor.permit is not None or a.owner is not owner or b.owner is not owner or a.tick+1!=b.tick or b.tick!=clock or a.cells!=b.cells:
            raise RuntimeError('unbound selected anchor/motor physical chronology')
        # An empty active inventory cannot constitute actual source access evidence.
        self.prepared=not self.refused and any(a.active) and not any(x and y for x,y in zip(a.active,a.spike))
    def next(self,owner,permit,clock):
        d=super().next(owner,permit,clock)
        if not self.refused:
            if self.prepared and self.events==0:self.pending=Decision(d.tick,4,'CURRENT_OBSERVED_EDGE_EVENTLESS_SOURCE_ANCHOR')
            else:self.pending=Decision(d.tick,20,'SOURCE_ANCHOR_EVENTFUL_OR_UNAVAILABLE' if self.events==0 else 'ACTUAL_EVENT_RELEASE')
        return self.pending
