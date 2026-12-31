"""M92 trusted current source-generation authority for a field lease.
Only constructor and monotone revoke own current state; all updates
revalidate full source snapshot. Fast per-tick pin/receipt/frame check
under this ownership contract, not arbitrary supplied current pins or
untrusted caller-mutable owner. No production activation.
"""
from copy import deepcopy
from dataclasses import dataclass
from .goal_context_owner import verify,frame,point
from .goal_field_receipt import FieldReceipt,resolve
from .intervention_geometry import _pin
@dataclass(frozen=True)
class Pin:
    owner:str
    registry:str
    generation:int
class GenerationAuthority:
    __slots__=('__owner','__registry','__pin','__installed','__plans','__correction')
    def __init__(self,owner,registry,*,expected_owner,expected_registry):
        verify(owner,registry,expected_owner,expected_registry)
        self.__owner=deepcopy(owner);self.__registry=deepcopy(registry);self.__pin=Pin(expected_owner,expected_registry,0);self.__installed=set();self.__plans={};self.__correction=None
        verify(self.__owner,self.__registry,expected_owner,expected_registry)
    def pin(self):return self.__pin
    def resolve(self,receipt,raw,cue,expected_receipt):
        p=self.__pin
        field=resolve(self.__owner,self.__registry,receipt,raw,cue,expected_owner=p.owner,expected_registry=p.registry,expected_receipt=expected_receipt)
        if field is not None:
            if len(self.__installed)>=4096 and expected_receipt not in self.__installed:raise ValueError('bounded installed receipts')
            self.__installed.add(expected_receipt)
        return field
    def revoke(self,group):
        p=self.__pin;o=self.__owner.revoke(group,self.__registry,expected_owner=p.owner,expected_registry=p.registry);op=o.digest()
        verify(o,self.__registry,op,p.registry);self.__owner=o;self.__pin=Pin(op,p.registry,p.generation+1);self.__installed.clear();self.__plans.clear();self.__correction=None;return self.__pin
    def correct(self,rows,old_group,replacement,*,expected_pin,expected_old_source):
        from .goal_chart_correction import correct
        p=self.__pin
        if p!=expected_pin:raise ValueError("stale correction generation")
        o,r,updated,receipt=correct(self.__owner,self.__registry,rows,old_group,replacement,expected_owner=p.owner,expected_registry=p.registry,expected_old_source=expected_old_source)
        self.__owner=o;self.__registry=r;self.__pin=Pin(o.digest(),r.digest(),p.generation+1);self.__installed.clear();self.__plans.clear();self.__correction=receipt
        return updated,receipt,self.__pin
    def prepare_binding(self,namespace):
        from .charted_field_binding import prepare
        p=self.__pin
        if type(namespace)is not int or not 0<=namespace<2**63:raise ValueError("stable bounded namespace")
        # No plan object escapes mutable Python ownership; return digest.
        plan=next((v for v in self.__plans.values() if v.namespace==namespace),None)
        if plan is not None:return plan.digest()
        if len(self.__plans)>=8:raise ValueError("bounded current binding plans")
        plan=prepare(self.__owner,self.__registry,expected_owner=p.owner,expected_registry=p.registry,namespace=namespace);d=plan.digest()
        self.__plans[d]=plan;return d
    def bind_field(self,receipt,raw,cue,*,expected_plan,expected_receipt):
        from .charted_field_binding import _bind_verified
        plan=self.__plans.get(expected_plan)
        if plan is None:return None
        v=self.resolve(receipt,raw,cue,expected_receipt)
        return _bind_verified(plan,receipt,v,expected_plan,expected_receipt)
    def compile_chart_guard(self,tree,protected,receipts,*,namespace,scale,amplitude=2.):
        from .source_chart_guard import SourceChartGuard
        pp=self.prepare_binding(namespace)
        return SourceChartGuard(self,self.__owner,self.__plans[pp],tree,tuple(protected),tuple(receipts),scale=scale,amplitude=amplitude)
    def compile_correction_guard(self,tree,correction,receipts,*,namespace,scale,amplitude=2.):
        # The correction must be the authoritative current transaction,
        # not a caller-chosen chart key or arbitrary sealed geometry.
        from .goal_chart_correction import Correction
        from .source_chart_guard import SourceChartGuard
        if type(correction)is not Correction or self.__correction is None or correction!=self.__correction or correction.new_owner!=self.__pin.owner or correction.new_registry!=self.__pin.registry:
            raise ValueError("foreign or stale correction transaction")
        key=(correction.state,correction.goal)
        protected=tuple((c.state,c.goal) for c in self.__owner.charts if (c.state,c.goal)!=key and not set(c.groups)&set(self.__owner.retired))
        pp=self.prepare_binding(namespace)
        return SourceChartGuard(self,self.__owner,self.__plans[pp],tree,protected,tuple(receipts),scale=scale,amplitude=amplitude,allowed=(key,))
    def check_bound(self,receipt,bound,raw,cue,*,installed_pin,expected_plan,expected_receipt,expected_bound):
        from .charted_field_binding import BoundField,_bind_verified
        plan=self.__plans.get(expected_plan)
        if plan is None or type(bound)is not BoundField or bound._seal!=bound.digest() or bound.digest()!=expected_bound:return False
        if not self.check_installed(receipt,raw,cue,installed_pin=installed_pin,expected_receipt=expected_receipt):return False
        # The receipt passed full source resolve before installation;
        # current source generation/plan still match. Recompute exact M.
        return bound==_bind_verified(plan,receipt,receipt.field,expected_plan,expected_receipt)
    def check_installed(self,receipt,raw,cue,*,installed_pin,expected_receipt):
        # The installed receipt must already have been fully resolved by
        # this authority. Generation comparison is authoritative because
        # only monotone revoke changes the privately owned source snapshot.
        if expected_receipt not in self.__installed or self.__pin!=installed_pin or type(receipt)is not FieldReceipt or receipt.owner_pin!=self.__pin.owner or receipt.registry_pin!=self.__pin.registry or receipt._seal!=receipt.digest() or receipt.digest()!=expected_receipt:return False
        try:return receipt.frame_pin==_pin(('measured-frame',frame(raw))) and receipt.cue_pin==_pin(('numeric-goal',point(cue)))
        except ValueError:return False
