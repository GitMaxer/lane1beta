"""Wave54: bounded, outcome-blind coverage scheduling and direct contact
lookup. Delivered target credit + observed presynaptic activity indicate
opportunity, not causal gain. A single terminal intervention tests ALL
held-out observations, including antagonistic and irrelevant episodes.
"""
from dataclasses import dataclass
import math
import numpy as np
from adaptive_connectome_consolidation import FactorizedConnectomeStore,MotifConsensus


@dataclass(frozen=True)
class EvidencePolicy:
    minimum:int=4
    maximum:int=16

    def __post_init__(self):
        if (type(self.minimum) is not int or type(self.maximum) is not int
            or not 4<=self.minimum<=self.maximum<=32):
            raise ValueError("coverage bounds")


@dataclass(frozen=True)
class EvidenceSample:
    episode_id:int
    target_credit:float
    source_peak:float
    opportunity:bool


class CoverageWindow:
    """Sequential admission based exclusively on delivered local signals.
    No replay outcome enters the stopping rule. Every observation stays in
    the tape, and a timeout is not permission to install a contact.
    """
    def __init__(self,cutoff,source_floor,required,policy=EvidencePolicy()):
        if (type(cutoff) is not int or cutoff<0 or type(required) is not int
                or not 2<=required<=policy.maximum or not math.isfinite(source_floor)
                or not 0<source_floor<=2):
            raise ValueError("coverage domain")
        self.cutoff=cutoff;self.source_floor=float(source_floor)
        self.required=required;self.policy=policy;self.samples=[];self.hits=0

    @property
    def status(self):
        if len(self.samples)>=self.policy.minimum and self.hits>=self.required:return "covered"
        if len(self.samples)>=self.policy.maximum:return "coverage_timeout"
        return "collecting"

    def observe(self,episode_id,target_credit,source_peak):
        last=self.samples[-1].episode_id if self.samples else self.cutoff
        if (self.status!="collecting" or type(episode_id) is not int or episode_id<=last
               or not math.isfinite(target_credit) or abs(target_credit)>1
               or not math.isfinite(source_peak) or not 0<=source_peak<=2):
            raise ValueError("coverage observation")
        hit=bool(target_credit>0 and source_peak>=self.source_floor)
        self.samples.append(EvidenceSample(episode_id,float(target_credit),float(source_peak),hit))
        self.hits+=int(hit)
        return self.status

    def receipt(self):
        return dict(status=self.status,required=self.required,hits=self.hits,
                    minimum=self.policy.minimum,maximum=self.policy.maximum,
                    samples=tuple(self.samples))


class IndexedConnectomeStore(FactorizedConnectomeStore):
    """The existing row->component map IS the index. No second mutable
    cache, no additional retained numeric payload. Read only the contact's
    absolute structural/weight groups or immutable base values. Archived
    images remain readable but the motif registry only admits active UIDs.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.contact_reads=0

    def contact(self,uid,source,slot):
        self._allowed(uid)
        if (type(source) is not int or type(slot) is not int
                or not 0<=source<self.n or not 0<=slot<self.base[0].shape[1]):
            raise ValueError("contact geometry")
        self.contact_reads+=1
        row=self.zrows+source
        t=int(self.base[0][row,slot]);g=int(self.base[2][row,slot]);w=float(self.base[1][row,slot])
        for key in self.banks.get(uid,{}).get(row,()):
            if key[0]==0:
                a,b=self.pool[key]
                t=int(np.frombuffer(a,dtype=np.int64)[slot])
                g=int(np.frombuffer(b,dtype=np.int64)[slot])
            elif key[0]==1:
                w=float(np.frombuffer(self.pool[key][0],dtype=np.float32)[slot])
        return t,g,w


class IndexedMotifConsensus(MotifConsensus):
    def live(self,store,exclude=None):
        active=set(store.occupants.values())
        out=[]
        for v in self.entries.values():
            if v.uid not in active or v.uid==exclude:continue
            t,g,w=store.contact(v.uid,v.source,v.slot)
            if t==v.target and g==v.generation and w>0:out.append(v)
        return out
