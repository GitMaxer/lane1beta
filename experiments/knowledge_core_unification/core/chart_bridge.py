"""Connect actual qualified role observations to a scoped learned chart.
Numerical predictions are not observed statements or native directions.
"""
from dataclasses import dataclass
from types import MappingProxyType
from collections import defaultdict
import numpy as np
from scoped_charts import ScopedCharts
from knowledge_core import KnowledgeCore, Cue

@dataclass(frozen=True)
class Measurement:
    category:int
    context:int
    partner:int
    value:float
    event_id:str
    group:str
    stage:str

class Measurements:
    """Trusted explicitly paired source records; groups are declared.
    Scalar rows must have coherent witnesses. No simulated independent
    measurements are manufactured here; external fixture supplies receipts.
    """
    def __init__(self,max_events=200_000):
        self.events={};self.rows=defaultdict(list);self.revoked=set();self.epoch=0;self.cap=max_events
    def add(self,r:Measurement):
        if not isinstance(r,Measurement) or any(type(v)is not int or v<0 for v in (r.category,r.context,r.partner)) or type(r.value) not in (int,float) or not np.isfinite(r.value) or abs(r.value)>1e6 or not r.event_id or not r.group or r.stage not in ("fit","val","cal"):
            raise ValueError("invalid measured source")
        old=self.events.get(r.event_id)
        if old is not None:
            if old!=r:raise ValueError("measurement identity conflict")
            return
        if len(self.events)>=self.cap:raise ValueError("measurement cap")
        self.events[r.event_id]=r;self.rows[(r.category,r.context,r.partner)].append(r);self.epoch+=1
    def revoke(self,event_id):
        row=self.events[event_id]
        if event_id in self.revoked:return row
        self.rows[(row.category,row.context,row.partner)].remove(row)
        self.revoked.add(event_id);self.epoch+=1
        return row
    def dataset(self,categories):
        x=[[],[],[]];y=[[],[],[]];groups=[set(),set(),set()];deps=[]
        ix={"fit":0,"val":1,"cal":2}
        for key,rows in sorted(self.rows.items()):
            if key[0] not in categories or not rows:continue
            val={(r.value,r.stage)for r in rows}
            if len(val)!=1 or len({r.group for r in rows})<2:raise ValueError("unqualified scalar row")
            value,stage=next(iter(val));j=ix[stage]
            x[j].append(key);y[j].append(value)
            groups[j].update(r.group for r in rows);deps.extend((r.event_id,r.group,key,r.value,r.stage)for r in rows)
        if any(groups[i]&groups[j]for i in range(3)for j in range(i)):raise ValueError("source group split leakage")
        return tuple(v for a,b in zip(x,y)for v in (np.asarray(a,dtype=np.int64).reshape(-1,3),np.asarray(b,dtype=float))),tuple(sorted(deps))

class ChartBridge:
    """Explicit coordinate registry and observed classification query.
    Role output must first be freshly qualified by KnowledgeCore.
    """
    def __init__(self,core,scope_to_context,category_coordinates,partner_coordinates,measurements,parents,seed=0):
        self.core=core
        def mapping(d):
            if any(type(k)is not str or type(v)is not int or v<0 for k,v in d.items())or len(set(d.values()))!=len(d):raise ValueError("coordinate registry")
            return MappingProxyType(dict(d))
        self.scopes=mapping(scope_to_context);self.categories=mapping(category_coordinates);self.partners=mapping(partner_coordinates)
        pa=np.asarray(parents)
        if pa.ndim!=1 or pa.dtype.kind not in "iu" or np.any(pa<0):raise ValueError("typed observed parents")
        self.measurements=measurements;self.parents=tuple(map(int,pa));self.seed=seed;self.state=None;self.bound={};self.epoch=-1
    def fit(self,n,c,k):
        xs,deps=self.measurements.dataset(set(range(n)))
        self.state=ScopedCharts.fit(n,c,k,self.parents[:n],*xs,self.seed)
        self.bound={i:r for i,r in enumerate(deps)};self.epoch=self.measurements.epoch
    def _active_deps(self):
        if self.state is None:return False
        if self.epoch==self.measurements.epoch:return True
        # Compare actual current receipt membership/bytes for every admitted
        # old dependency, not an epoch alone (new category cannot invalidate old).
        for e,g,key,v,stage in self.bound.values():
            if e in self.measurements.revoked or not any(r.event_id==e and r.group==g and r.value==v and r.stage==stage for r in self.measurements.rows.get(key,())):
                return False
        self.epoch=self.measurements.epoch
        return True
    def extend(self,category):
        if not self._active_deps():raise ValueError("stale chart evidence")
        xs,deps=self.measurements.dataset({category})
        gsold={r[1]for r in self.bound.values()}
        if gsold&{r[1]for r in deps}:raise ValueError("extension reuses old provenance group")
        self.state=self.state.extend(category,self.parents[category],*xs)
        for r in deps:self.bound[len(self.bound)]=r
        self.epoch=self.measurements.epoch
    def predict(self,scope,cues,target_role,partner_identity):
        original=self.core.query(scope,cues,target_role)
        if original.status!="observed":return dict(status="UNKNOWN",reason=original.status)
        if not self._active_deps():return dict(status="UNKNOWN",reason="stale_chart_evidence")
        if not any(c.role=="attribute" and c.identity==partner_identity for c in cues):return dict(status="UNKNOWN",reason="partner_not_observed_in_query")
        try:
            row=(self.categories[original.identity],self.scopes[scope],self.partners[partner_identity])
        except KeyError:
            return dict(status="UNKNOWN",reason="unmapped_coordinate")
        result=self.state.predict(row)
        return dict(**result,grounded_category=original.identity,source_proof=original.proof,execution_permitted=False)
