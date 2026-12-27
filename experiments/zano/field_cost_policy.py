"""Causal measured zonal routing arbiter; timing never authorizes physics."""
from dataclasses import dataclass


@dataclass
class _Bucket:
    dense: float | None = None
    indexed: float | None = None
    count: int = 0
    last: str = "dense"


class FieldCostPolicy:
    def __init__(self):
        self.buckets={}

    def choose(self,changed,zones):
        if type(changed) is not int or type(zones) is not int or not 0<=changed<=zones or zones<=0:
            raise ValueError("field cost geometry")
        if changed==0:
            return None,"dense","unchanged"
        key=0 if changed*4<=zones else 1 if changed*2<=zones else 2
        b=self.buckets.setdefault(key,_Bucket())
        if b.indexed is None:
            return key,"indexed","explore_indexed"
        if b.dense is None:
            return key,"dense","explore_dense"
        if b.count%8==0:
            return key,("indexed" if b.last=="dense" else "dense"),"refresh"
        if b.last=="dense":
            mode="indexed" if b.indexed<.95*b.dense else "dense"
        else:
            mode="dense" if b.dense<.95*b.indexed else "indexed"
        return key,mode,"measured"

    def observe(self,key,mode,elapsed_ns):
        if key is None:
            return
        if key not in self.buckets or mode not in ("dense","indexed") or type(elapsed_ns) is not int or elapsed_ns<=0:
            raise ValueError("field cost observation")
        b=self.buckets[key]
        old=getattr(b,mode)
        setattr(b,mode,float(elapsed_ns) if old is None else .75*old+.25*elapsed_ns)
        b.count+=1
        b.last=mode
