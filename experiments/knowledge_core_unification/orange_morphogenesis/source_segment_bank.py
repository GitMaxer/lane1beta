"""M138 process-owned current chart routing to a frozen rich segment bank.

Known source-chart assignments come from validated current receipts; each
native column has one immutable base M afferent prefix and bounded extra
segments. Only that route's extra conductance enters real native step.
Source generation change makes the current lease stale; explicit same
chart/route refresh replaces M only, or transactionally withdraws to
stock while preserving actual physical state. Diagnostic, not default.
"""
from dataclasses import dataclass
from copy import deepcopy
import math
import numpy as np
import torch
from ziwago.core.dendrite import DendriticTree
from .goal_generation_authority import GenerationAuthority
from .goal_field_receipt import FieldReceipt
from .layered_dendrite import LayeredDendrite
from .live_field_lease import physical_image,equal_image,FIXED_FIELDS

def _clone_weights(pair):
    if type(pair)is not tuple or len(pair)!=2:raise ValueError('validated native afferent pair')
    m,w=pair
    if not torch.is_tensor(m) or not torch.is_tensor(w) or m.ndim!=1 or m.shape!=(256,) or m.dtype!=torch.long or w.ndim!=2 or w.shape[1]!=256 or not w.is_floating_point() or not bool(torch.isfinite(w).all()) or bool((w.abs()>3).any()) or bool((m<0).any()) or bool((m>=w.shape[0]).any()):raise ValueError('bounded masked native weight pair')
    if bool((w*(torch.arange(w.shape[0],device=m.device)[:,None]!=m[None,:])).abs().max()>0):raise ValueError('foreign mask weights')
    return m.detach().clone(),w.detach().clone()

def _gain(x):
    if not math.isfinite(x) or not 0<x<=2:raise ValueError('bounded physical afferent gain')
    return float(x)

class SegmentBank:
    __slots__=('__authority','__namespace','__base','__extra','__routes','__verified_pin')
    def __init__(self,authority,namespace,base_weights,segment_weights,assignments):
        if type(authority)is not GenerationAuthority:raise ValueError('trusted current source owner')
        self.__authority=authority;self.__namespace=namespace;self.__verified_pin=authority.pin();pp=authority.prepare_binding(namespace)
        self.__base=tuple(_clone_weights(v) for v in base_weights)
        if not self.__base or len(segment_weights)>8:raise ValueError('bounded nonempty native bank')
        self.__extra=tuple(tuple(_clone_weights(w) for w in seg) for seg in segment_weights)
        if any(len(s)!=len(self.__base) for s in self.__extra):raise ValueError('native bank cardinality')
        routes={}
        for receipt,raw,cue,slot in assignments:
            if slot is not None and (type(slot)is not int or not 0<=slot<len(self.__extra)):raise ValueError('bounded route')
            if type(receipt)is not FieldReceipt:raise ValueError('qualified source receipt')
            b=authority.bind_field(receipt,raw,cue,expected_plan=pp,expected_receipt=receipt.digest())
            if b is None or len(b.field)!=256 or b.chart in routes:raise ValueError('unique qualified chart assignment')
            routes[b.chart]=slot
        if not routes:raise ValueError('nonempty witnessed routes')
        self.__routes=routes
    def pin(self):return self.__authority.pin()
    def qualify(self,receipt,raw,cue):
        a=self.__authority;p=a.pin();plan=a.prepare_binding(self.__namespace)
        if type(receipt)is not FieldReceipt:return None
        b=a.bind_field(receipt,raw,cue,expected_plan=plan,expected_receipt=receipt.digest())
        if b is None or b.chart not in self.__routes or len(b.field)!=256 or a.pin()!=p:return None
        return p,plan,b,self.__routes[b.chart]
    def check(self,receipt,b,raw,cue,p,plan,slot):
        if b.chart not in self.__routes or self.__routes[b.chart]!=slot:return False
        return self.__authority.check_bound(receipt,b,raw,cue,installed_pin=p,expected_plan=plan,expected_receipt=receipt.digest(),expected_bound=b.digest())
    def install(self,columns,receipt,raw,cue,*,seed,gain,extra_gain):
        a=self.qualify(receipt,raw,cue)
        if a is None:return None
        p,plan,b,slot=a;g=_gain(gain);eg=_gain(extra_gain)
        columns=tuple(columns);stock=tuple(c.dendrite for c in columns)
        if len(columns)!=len(self.__base) or any(type(d)is not DendriticTree or d.d!=64 for d in stock):raise ValueError('validated native column owners')
        staged=[]
        for i,d in enumerate(stock):
            x=torch.as_tensor(b.field,dtype=d.w_syn.dtype,device=d.w_syn.device)
            extra=None if slot is None else x
            v=LayeredDendrite(d,x,seed=seed+i,gain=g,pretrained=self.__base[i],extra=extra,extra_gain=eg,extra_seed=seed+100+i,extra_pretrained=None if slot is None else self.__extra[slot][i])
            staged.append(v)
        if self.pin()!=p:return None
        for c,v in zip(columns,staged):c.dendrite=v
        return SegmentLease(self,columns,stock,tuple(staged),receipt,p,plan,b,slot)

@dataclass
class SegmentLease:
    bank:SegmentBank
    columns:tuple
    stock:tuple
    active_owners:tuple
    receipt:FieldReceipt
    installed_pin:object
    plan:object
    bound:object
    slot:object
    active:bool=True
    def _checked(self):
        if not (len(self.columns)==len(self.stock)==len(self.active_owners)):raise ValueError('column cardinality')
        for c,d,w in zip(self.columns,self.stock,self.active_owners):
            if c.dendrite is not w or type(w)is not LayeredDendrite or type(d)is not DendriticTree or w.native_d!=d.d or w.n!=d.n or w.k!=d.k:raise ValueError('foreign physical owner')
            if not torch.equal(w.w_syn[:,:d.d],d.w_syn) or not torch.equal(w.mask[:d.d],d.mask) or any(not torch.equal(getattr(w,k),getattr(d,k)) for k in FIXED_FIELDS):raise ValueError('stock afferents changed')
    def close(self):
        if not self.active:return True
        self._checked();staged=[physical_image(w) for w in self.active_owners]
        for c,d,img in zip(self.columns,self.stock,staged):
            for k,v in img.items():setattr(d,k,v)
            d._branch_mask_cache=None;d._branch_mask_key=None;c.dendrite=d
        assert all(equal_image(physical_image(d),img) for d,img in zip(self.stock,staged))
        self.active=False;return True
    def enforce(self,raw,cue):
        if not self.active:return False
        if not self.bank.check(self.receipt,self.bound,raw,cue,self.installed_pin,self.plan,self.slot):self.close();return False
        self._checked();return True
    def refresh(self,receipt,raw,cue,*,gain,extra_gain):
        if not self.active:return False
        if self.bank.pin()==self.installed_pin:raise ValueError('source generation has not changed')
        if type(receipt)is not FieldReceipt or receipt.frame_pin!=self.receipt.frame_pin or receipt.cue_pin!=self.receipt.cue_pin:self.close();return False
        a=self.bank.qualify(receipt,raw,cue)
        if a is None or a[2].chart!=self.bound.chart or a[3]!=self.slot:self.close();return False
        p,plan,b,slot=a;g=_gain(gain);eg=_gain(extra_gain);self._checked();staged=[]
        for w in self.active_owners:
            nxt=deepcopy(w);x=torch.as_tensor(b.field,dtype=w.rich.dtype,device=w.rich.device);norm=torch.linalg.vector_norm(x)
            if not bool(torch.isfinite(norm)) or float(norm)<=1e-12:self.close();return False
            nxt.rich=x/norm;nxt.gain=g;nxt.select_extra(None if slot is None else x,eg)
            if not equal_image(physical_image(w),physical_image(nxt)) or not torch.equal(w.w_syn,nxt.w_syn) or not torch.equal(w.extra_w,nxt.extra_w):raise AssertionError('M-only segment continuity')
            staged.append(nxt)
        if self.bank.pin()!=p:self.close();return False
        for c,w in zip(self.columns,staged):c.dendrite=w
        self.active_owners=tuple(staged);self.receipt=receipt;self.installed_pin=p;self.plan=plan;self.bound=b
        return True
