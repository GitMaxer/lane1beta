"""Bounded independent binary g preference; physical reconstruction objective only.
This module is a detached controller/criterion. Actual native runner validates
source, exact dose, state/RNG and event receipts before invoking update().
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np

GAINS=(tuple(np.asarray([4,1,4,1,4,1,4,1],float)/20),tuple(np.asarray([1,4,1,4,1,4,1,4],float)/20))
ERROR_TARGET=1e-4
ERROR_DIFFERENCE=5e-5
BURDEN_DIFFERENCE=1e-4
SHAM_FLOOR=.1

@dataclass(frozen=True)
class PhysicalScore:
    error:float
    atp_reserve:float
    ado_burden:float
    load:float
    complete_support:bool
    def __post_init__(self):
        if not np.isfinite([self.error,self.atp_reserve,self.ado_burden,self.load]).all() or self.error<0 or not 0<=self.atp_reserve<=1 or not 0<=self.ado_burden<=1 or self.load<0 or type(self.complete_support) is not bool:raise ValueError('invalid observed physical objective')
    @property
    def burden(self):return 1-self.atp_reserve+self.ado_burden

@dataclass(frozen=True)
class Assessment:
    source:str
    pair_pin:str
    matched:bool
    distinct:bool
    informative:bool
    preference:int # +1 prefers A, -1 prefers B, 0 abstains/no credit
    reason:str
    error_delta:float|None=None
    burden_delta:float|None=None


def assess(source,pair_pin,a,b,sa,sb,*,matched,distinct):
    """Preregistered criterion; valid route vs valid route, sham is only control.

    Positive quality = event-qualified factual inverse error <= target.
    Reward only substantial physical differences, not spike count or arbitrary
    rounding. When both quality-pass, favor materially lower error without
    burden regression, or materially lower measured burden without error
    regression. Energy variable is reserve/adenosine proxy, not joules.
    """
    if type(source) is not str or not source or type(pair_pin) is not str or not pair_pin or type(matched) is not bool or type(distinct) is not bool:raise ValueError('invalid physical assessment identity')
    def out(info,sign,reason,de=None,db=None):return Assessment(source,pair_pin,matched,distinct,info,sign,reason,de,db)
    if not matched:return out(False,0,'unmatched_physical_pair_or_missing_arm')
    if not distinct:return out(False,0,'no_realized_valid_gain_contrast')
    if any(type(x) is not PhysicalScore or not x.complete_support for x in (a,b,sa,sb)):return out(False,0,'incomplete_actual_event_support')
    if min(sa.error,sb.error)<SHAM_FLOOR:return out(False,0,'sham_negative_control_not_informative')
    de=b.error-a.error;db=b.burden-a.burden
    def wins(x,y):
        if x.error>ERROR_TARGET:return False
        quality=(y.error-x.error)>=ERROR_DIFFERENCE and y.burden-x.burden>=-BURDEN_DIFFERENCE
        cost=(y.burden-x.burden)>=BURDEN_DIFFERENCE and y.error-x.error>=-ERROR_DIFFERENCE and y.error<=ERROR_TARGET
        return quality or cost
    wa,wb=wins(a,b),wins(b,a)
    if wa==wb:return out(False,0,'no_material_pareto_preference',de,db)
    return out(True,1 if wa else -1,'material_actual_physical_preference',de,db)


def feature(field,atp,ado):
    """Known HKB support geometry and observed physiology, no target answer."""
    f=np.asarray(field);a=np.asarray(atp,float);d=np.asarray(ado,float)
    if f.shape!=(64,4) or not np.isfinite(f).all() or np.any(f<0) or a.shape!=(2,) or d.shape!=(2,) or not np.isfinite(np.r_[a,d]).all() or np.any((np.r_[a,d]<0)|(np.r_[a,d]>1)):raise ValueError('invalid actual routing feature')
    s=np.count_nonzero(np.any(f.reshape(8,8,4)>0,axis=2),axis=1)/8
    x=np.r_[1.,s,a,d];return x/np.linalg.norm(x)


class Preference:
    """Separate independent W, fit-source/event pair one-time credit only."""
    def __init__(self,fit,held,*,eta=.5,threshold=.05):
        self.fit=frozenset(fit);self.held=frozenset(held)
        if not self.fit or not self.held or self.fit&self.held or not 0<eta<=1 or not 0<=threshold<=1:raise ValueError('source disjoint fit/held inventory')
        self.eta=eta;self.threshold=threshold;self._w=np.zeros(13);self._used=set();self._sources=set();self.frozen=False;self.updates=0
    @property
    def pin(self):return sha256(self._w.tobytes()).hexdigest()
    @property
    def weights(self):return tuple(float(v) for v in self._w)
    def _checked(self,x):
        a=np.asarray(x,float)
        if a.shape!=(13,) or not np.isfinite(a).all() or abs(np.linalg.norm(a)-1)>1e-10:raise ValueError('normalized feature required')
        return a
    def predict(self,x):
        s=float(self._w@self._checked(x));return (1 if s>self.threshold else -1 if s< -self.threshold else 0),s
    def update(self,receipt,x):
        if self.frozen or type(receipt) is not Assessment or receipt.source not in self.fit or receipt.pair_pin in self._used or receipt.source in self._sources:raise ValueError('unregistered, held, replayed or frozen fit')
        a=self._checked(x)
        if receipt.informative and (not receipt.matched or not receipt.distinct or type(receipt.preference) is not int or receipt.preference not in (-1,1)):raise ValueError('physical assessment not qualified')
        if not receipt.informative and receipt.preference!=0:raise ValueError('noninformative receipt cannot give preference')
        self._used.add(receipt.pair_pin);self._sources.add(receipt.source)
        if receipt.informative:self._w=np.clip(self._w+self.eta*receipt.preference*a,-2.,2.);self.updates+=1
        return self.pin
    def freeze(self):self.frozen=True;return self.pin
