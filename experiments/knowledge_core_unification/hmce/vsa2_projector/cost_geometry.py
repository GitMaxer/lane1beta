"""Evidence-calibrated path cost proxy, units supplied by measurement receipts."""
from dataclasses import dataclass,asdict
import numpy as np
from .intrinsic import upper_binomial
from .semantic_atlas import _vec,_sha,_text
from .experience import _hex
from .metric_geometry import movement_cost
from .resonant_binding import MetabolicState

@dataclass(frozen=True)
class PathEvent:
    group:str
    source:str
    start:tuple
    end:tuple
    cost:float
    unit:str
    origin:str="observed"
    def __post_init__(self):
        _text(self.group);_hex(self.source);_text(self.unit)
        object.__setattr__(self,"start",_vec(self.start));object.__setattr__(self,"end",_vec(self.end))
        if self.origin!="observed" or not np.isfinite(self.cost) or self.cost<=0:raise ValueError("measured positive cost required")

@dataclass(frozen=True)
class CostProfile:
    unit:str
    metric:str
    slope:float
    intercept:float
    fit_max:float
    qualified:bool
    receipt:str
    def predict(self,start,end,state,width):
        if type(state) is not MetabolicState or width not in (256,512):raise ValueError("explicit codec budget")
        x=movement_cost(start,end)[self.metric]
        if width>state.ceiling():return {"status":"deferred_metabolic_budget","cost":None}
        if not self.qualified or x>self.fit_max:return {"status":"uncalibrated_cost","cost":None}
        return {"status":"candidate","cost":self.intercept+self.slope*x,"unit":self.unit,
                "energy_claim":False,"receipt":self.receipt}

def fit_cost(fit,select,cal):
    parts=tuple(map(tuple,(fit,select,cal)));fit,select,cal=parts;groups=set();sources=set();unit=None
    for part in parts:
        if not 8<=len(part)<=512:raise ValueError("8..512 independent path events")
        for e in part:
            if type(e) is not PathEvent or e.group in groups or e.source in sources:raise ValueError("path event overlap")
            groups.add(e.group);sources.add(e.source)
            if unit is None:unit=e.unit
            if unit!=e.unit:raise ValueError("incommensurate path costs")
    def x(rows,metric):return np.array([movement_cost(e.start,e.end)[metric] for e in rows])
    def y(rows):return np.array([e.cost for e in rows])
    choices=[]
    for mode in ("l1","l2","linf"):
        fx=x(fit,mode);fy=y(fit)
        s=max(0.,float(np.cov(fx,fy,ddof=0)[0,1]/max(np.var(fx),1e-12)))
        b=max(0.,float(fy.mean()-s*fx.mean()))
        err=np.abs(b+s*x(select,mode)-y(select))/y(select)
        choices.append((float(np.median(err)),mode,s,b,float(fx.max())))
    _,m,s,b,limit=min(choices)
    cx=x(cal,m);err=np.abs(b+s*cx-y(cal))/y(cal)
    bad=int(np.sum((err>.2)|(cx>limit)));upper=upper_binomial(bad,len(cal))
    return CostProfile(unit,m,s,b,limit,len(cal)>=12 and upper<=.25,_sha([[asdict(e) for e in p] for p in parts])),{"cal_n":len(cal),"cal_bad":bad,"upper95":upper,"selection":choices}
