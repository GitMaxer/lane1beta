"""Layout-only affine packing bound for a declared erasure environment."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory,_build
from experiments.knowledge_core_unification.hkb.erasure import TANGENT
from experiments.knowledge_core_unification.hkb.superposition import Slot,_probe
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.hkb.joint import factual

@dataclass(frozen=True)
class Plan:
    groups:tuple
    width:int
    seed:int
    fraction:float
    checked:int
    unsupported:tuple
    max_condition:float


def choose(slots,width,seed,fraction,*,cal_seed,calibrate=True):
    require(type(slots) is tuple and slots and all(type(s) is Slot for s in slots) and width in (256,512) and 0<=fraction<=.5,'bounded layout and known-erasure target')
    require(all(a.key<b.key for a,b in zip(slots,slots[1:])),'sorted unique layout')
    live=width-int(width*fraction);cap=int(.9*live);groups=[];unsupported=[];start=0;checked=0;maximum=0.
    while start<len(slots):
        end=start;free=raw=0;counts=[]
        while end<len(slots):
            c=slots[end].mask.bit_count()
            if free+3*c>cap or raw+4*c>width:break
            free+=3*c;raw+=4*c;counts.append(free);end+=1
        if end==start:
            unsupported.append(slots[start].key);start+=1;continue
        if not calibrate:groups.append(slots[start:end]);start=end;continue
        A=np.column_stack([s.columns(width,seed) for s in slots[start:end]])
        T=(A.reshape(width,-1,4)@TANGENT).reshape(width,-1)
        rng=np.random.default_rng(cal_seed+104729*start);masks=[np.ones(width,dtype=bool)]
        for _ in range(6):
            a=np.ones(width,dtype=bool);a[rng.choice(width,width-live,replace=False)]=False;masks.append(a)
        def gate(k):
            nonlocal checked
            largest=0.
            for mask in masks:
                z=T[mask,:counts[k-1]];eig=np.linalg.eigvalsh(z.T@z);checked+=1
                if eig[0]<=0:return None
                c=float(np.sqrt(eig[-1]/eig[0]));largest=max(largest,c)
                if c>24:return None
            return largest
        lo=1;hi=end-start;best=0;bc=0.
        while lo<=hi:
            mid=(lo+hi)//2;v=gate(mid)
            if v is None:hi=mid-1
            else:best=mid;bc=v;lo=mid+1
        if best==0:unsupported.append(slots[start].key);start+=1;continue
        maximum=max(maximum,bc);groups.append(slots[start:start+best]);start+=best
    return Plan(tuple(groups),width,seed,float(fraction),checked,tuple(unsupported),maximum)


def materialize(memory,plan):
    """Use actual current source fields solely to build new explicit research blocks."""
    require(type(memory) is AffineMemory and memory.current() and memory.content_current() and memory.width==plan.width and memory.seed==plan.seed,'current matching affine source')
    actual=tuple(s for b in memory.blocks for s in b.slots)
    listed=tuple(s for group in plan.groups for s in group)
    omitted=set(plan.unsupported)
    require(len(omitted)==len(plan.unsupported) and omitted.issubset({s.key for s in actual})
            and listed==tuple(s for s in actual if s.key not in omitted), 'plan partitions exact current directory')
    epoch=memory.owner._atlas.epoch;out=[]
    for group in plan.groups:
        items=[]
        for slot in group:
            f=factual(memory.owner,_probe(slot.key));require(Slot.from_facts(slot.key,f)==slot,'current exact slot witness')
            items.append((slot,f.paired))
        out.extend(_build(items,memory.width,memory.seed,{}))
    require(memory.owner._atlas.epoch==epoch,'concurrent source revision')
    return tuple(out)
