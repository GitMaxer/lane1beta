"""M115 current-generation chart guard with qualified physical inputs.

GenerationAuthority constructs from its private current immutable
snapshot and canonical plan. Update only through current bound receipts
for unprotected charts; old guard refuses after source generation changes.
This is a process-owner contract, not security against arbitrary Python
memory writes. Targets remain separately measured local physical voltage.
"""
import math
import numpy as np
import torch
from .compact_chart_guard import compact_chart_guard
from .local_dendritic_intervention import unit
from .protected_branch_solve import fit_protected_branch
from .grouped_physical_solve import fit_grouped_branch

class SourceChartGuard:
    def __init__(self,authority,owner,plan,tree,protected,receipts,*,scale,amplitude,allowed=None):
        if not math.isfinite(scale) or scale<=0 or not math.isfinite(amplitude) or not 0<amplitude<=12:raise ValueError('bounded calibrated gain')
        self.authority=authority;self.pin=authority.pin();self.plan_pin=plan.digest();self.protected=frozenset(protected);self.allowed=None if allowed is None else frozenset(allowed);self.scale=float(scale);self.amplitude=float(amplitude)
        if tree.d!=64+owner.width or not self.protected or len(self.protected)!=len(protected):raise ValueError('qualified chart scope')
        mapping={(m.state,m.goal):m for m in plan.maps};charts=[c for c in owner.charts if (c.state,c.goal) in self.protected]
        if len(charts)!=len(self.protected) or any(set(c.groups)&set(owner.retired) for c in charts):raise ValueError('independent current protected charts')
        inputs=[]
        for receipt,raw,cue in receipts:
            b=self._bind(receipt,raw,cue)
            if b.chart not in self.protected:raise ValueError('old receipt outside protected scope')
            inputs.append(self._physical(cue,b.field))
        self.guard=compact_chart_guard(tree,inputs,charts,lambda c,z:mapping[(c.state,c.goal)].encode(z),source_pin=self.plan_pin,amplitude=self.amplitude)
    def _check(self):
        if self.authority.pin()!=self.pin:raise ValueError('stale authorized chart guard')
    def _bind(self,receipt,raw,cue):
        self._check()
        b=self.authority.bind_field(receipt,raw,cue,expected_plan=self.plan_pin,expected_receipt=receipt.digest())
        if b is None:raise ValueError('stale or foreign source receipt')
        return b
    def _physical(self,cue,field):
        # Same hierarchical base gain as native warm Flat; cue norm retained.
        a=np.asarray(cue,float);z=np.asarray(field,float)
        gain=self.amplitude*min(np.linalg.norm(z)/self.scale,1.)
        return torch.from_numpy(np.concatenate((a,gain*unit(z)*np.linalg.norm(a))).astype(np.float32))[None,:]
    def _new(self,receipt,raw,cue):
        b=self._bind(receipt,raw,cue)
        if b.chart in self.protected or (self.allowed is not None and b.chart not in self.allowed):raise ValueError('new credit outside allowed source chart')
        return self._physical(cue,b.field)
    def step(self,tree,receipt,raw,cue,target,*,eta=.005,max_error=2e-6):
        x=self._new(receipt,raw,cue)
        return self.guard.step(tree,x,target,expected_source=self.plan_pin,eta=eta,max_error=max_error)
    def fit(self,tree,receipts,targets,*,groups=None,max_error=2e-6):
        xs=[self._new(*p) for p in receipts]
        if groups is None:return fit_protected_branch(tree,xs,targets,self.guard,expected_source=self.plan_pin,max_error=max_error)
        return fit_grouped_branch(tree,xs,targets,groups,self.guard,expected_source=self.plan_pin,max_error=max_error)
