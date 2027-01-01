"""Frozen dev-calibrated page decoder selection for sole compact HKB.

One bounded geometry cache; assign dense, implicit Walsh, or exact geometric
solve per current physical layout. No cached source fields/decoded flat M.
"""
from dataclasses import dataclass
from hashlib import sha256
from collections import Counter
from time import perf_counter_ns
import math
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.compact_hybrid import decode
from ..hkb.compact_batch import FactorCache,factor_decode
from ..purple_compact_sole_jan01.gate import CompactGate,CompactIssued
from ..purple_compact_sole_jan01.carrier import page_valid
from ..purple_compact_walsh_jan01.walsh import Layout,PairCache,build_factor,solve_page,layout_key,work_model,dense_work_model,digest

OPS=('exact','dense_build','dense_warm','walsh_build','walsh_warm')
@dataclass(frozen=True)
class Spec:
    key:bytes
    width:int
    rows:int
    q:int
    r:int
    slots:int
    dense_bytes:int
    walsh_bytes:int
    dense_work:int
    walsh_work:int
    @classmethod
    def from_page(cls,page):
        l=Layout.from_page(page,True)
        return cls(l.signature,l.width,l.rows,l.q,l.r,len(l.keys),16*l.q*l.rows+112,
                   l.bytes()+4*l.r*(l.r+1)+8*l.rows+72,dense_work_model(l),work_model(l))
    def features(self,op):
        # Only structural size/rank/density. Conditioning is independently
        # certified by the chosen exact geometry builder, never a learned flag.
        m,q,r,s,w=self.rows,self.q,self.r,self.slots,self.width
        if op in ('exact','dense_build'):return [1.,(m*q*q+q*q*q)/1e6,m*q/1e4,q/m]
        if op=='dense_warm':return [1.,m*q/1e4,q/100]
        if op=='walsh_build':return [1.,s*(s+1)/2*w*np.log2(w)/1e4,r**3/1e6,q*q/1e4]
        if op=='walsh_warm':return [1.,s*w*np.log2(w)/1e4,r*r/1e4]
        raise ValueError(op)
    def wire(self):return (self.key.hex(),self.width,self.rows,self.q,self.r,self.slots,self.dense_bytes,self.walsh_bytes,self.dense_work,self.walsh_work)

@dataclass(frozen=True)
class CostModel:
    coefficients:tuple
    horizon:int=32
    interval:int=16
    prior_weight:float=4.
    initial_touches:float=2.
    unit:int=4096
    @classmethod
    def parse(cls,obj):
        c=tuple((op,tuple(map(float,obj['coefficients'][op])))for op in OPS)
        require(all(all(np.isfinite(v)and v>=0 for v in x)for _,x in c),'nonnegative calibrated costs')
        return cls(c,int(obj['horizon']),int(obj['interval']),float(obj['prior_weight']),float(obj['initial_touches']),int(obj['unit']))
    def predict(self,spec,op):
        c=dict(self.coefficients)[op];x=spec.features(op)
        require(len(c)==len(x),'frozen cost feature count')
        return max(.005,float(np.dot(c,x)))
    def wire(self):return dict(coefficients={k:list(v)for k,v in self.coefficients},horizon=self.horizon,interval=self.interval,prior_weight=self.prior_weight,initial_touches=self.initial_touches,unit=self.unit)

@dataclass(frozen=True)
class DenseFactor:
    key:bytes
    shape:tuple
    matrix:bytes
    dual:bytes
    pin:bytes
    @classmethod
    def build(cls,page):
        f=FactorCache(0).get(page)
        if f is None:return None
        a,d=f;key=layout_key(page,True);shape=a.shape;ab=a.astype('<f8').tobytes();db=d.astype('<f8').tobytes()
        pin=digest([key.hex(),shape,sha256(ab).hexdigest(),sha256(db).hexdigest()])
        return cls(key,shape,ab,db,pin)
    def bytes(self):return len(self.matrix)+len(self.dual)+112
    def intact(self):
        return self.pin==digest([self.key.hex(),self.shape,sha256(self.matrix).hexdigest(),sha256(self.dual).hexdigest()])
    def arrays(self,key):
        if self.key!=key or not self.intact():return None
        return np.frombuffer(self.matrix,'<f8').reshape(self.shape),np.frombuffer(self.dual,'<f8').reshape(self.shape[::-1])
    def get(self,page):return self.arrays(layout_key(page,True))

class _DenseView:
    def __init__(self,arrays):self.arrays=arrays
    def get(self,_):return self.arrays

def decode_dense(page,factor,key):
    arrays=factor.arrays(key)
    return None if arrays is None else factor_decode(page,_DenseView(arrays))

def _pareto(states):
    best=-float('inf');out={}
    for c,(v,path)in sorted(states.items()):
        if v>best+1e-10:out[c]=(v,path);best=v
    return out

class AdaptiveDecoder:
    """One realized factor per layout, capped plan/geometry cache.

    Capacity planning uses structural costs and request-page counts only.
    No source fields, candidate ranks, decoded outputs or measured held
    outcomes feed adaptation. Model and forecast hyperparameters frozen.
    """
    def __init__(self,model,budget,work_budget=32<<20,*,adapt=True):
        require(type(model)is CostModel and type(budget)is int and budget>=0 and type(work_budget)is int and work_budget>=0 and type(adapt)is bool,'bounded decoder/model')
        require(model.horizon>0 and model.interval>0 and model.prior_weight>0 and model.initial_touches>0 and model.unit>0,'frozen forecast parameters')
        self.model=model;self.budget=budget;self.work_budget=work_budget;self.adapt=adapt
        self.entries={};self.specs={};self.assignments={};self.counts={};self.batches=0.;self.steps=0;self.object_keys={};self.ordered_keys=()
        self.metadata=0;self.factor_bytes=0;self.stats=Counter();self.backend_stats={k:Counter()for k in ('dense','walsh','walsh_transient','exact','flat')}
        self.token=None;self.flat=False;self._bound_ok=False;self.no_plan=False
    def _identity(self,issued):return (id(issued.gate),id(issued),issued.epoch,issued.generation)
    def bound(self,issued):return self._bound_ok and self.token==self._identity(issued)
    def bind(self,issued):
        require(type(issued)is CompactIssued and type(issued.gate)is CompactGate and issued.current(),'qualified sole issuance')
        token=self._identity(issued)
        if self.token==token and self._bound_ok:return
        m=issued.memory;self.flat=m.policy.representation=='flat';old_specs=self.specs
        ordered=() if self.flat else tuple(Spec.from_page(p)for p in m.pages);specs={s.key:s for s in ordered}
        self.ordered_keys=tuple(s.key for s in ordered);self.object_keys={}if self.flat else {id(p):s.key for p,s in zip(m.pages,ordered,strict=True)}
        require(self.flat or len(specs)==len(m.pages),'duplicate structural page')
        self.specs=specs;self.token=token;self._bound_ok=False;self.no_plan=False
        for key in tuple(self.entries):
            if key not in specs:self._drop(key)
        self.counts={k:self.counts.get(k,0.)for k in specs}
        # Fixed conservative serialized metadata allowance includes each
        # descriptor, assignment, frequency, counts, key and model record.
        self.metadata=(len(encode([self.model.wire(),[s.wire()for s in specs.values()]]))+80*len(specs)+128)if specs else 0
        if self.metadata>self.budget:
            self.stats['metadata_fallback']+=1;self._clear();self.specs={};self.counts={};self.object_keys={};self.ordered_keys=();self.metadata=0;self.no_plan=True;self._bound_ok=True;return
        # Metadata growth on a structural churn cannot momentarily leave
        # retained factors over the declared planner+factor budget.
        while self.metadata+self.factor_bytes>self.budget and self.entries:
            victim=min(self.entries,key=lambda k:(self.counts.get(k,0.),k))
            self._drop(victim);self.stats['metadata_evictions']+=1
        self._bound_ok=True
        if self.flat:
            self.assignments={};self._clear();return
        if specs!=old_specs or not self.assignments:self._plan()
        else:self.stats['same_layout_rebinds']+=1
    def _drop(self,key):
        if key in self.entries:
            backend,f=self.entries.pop(key);self.factor_bytes-=f.bytes();self.stats['evictions']+=1
    def _clear(self):
        for k in tuple(self.entries):self._drop(k)
        self.assignments={}
    def _touches(self,spec):
        total=max(1,sum(s.slots for s in self.specs.values()))
        prior=min(1.,self.model.initial_touches*spec.slots/total)
        rate=(self.counts.get(spec.key,0.)+self.model.prior_weight*prior)/(self.batches+self.model.prior_weight)
        return max(.25,self.model.horizon*min(1.,rate))
    def _base(self,spec):
        # Exact Walsh construction can itself be cheaper than a full SVD
        # on a cold dense page. This is a geometry-only transient factor,
        # not a flat answer cache. Predicted solely by frozen dev model.
        exact=self.model.predict(spec,'exact') if spec.dense_work<=self.work_budget else float('inf')
        transient=self.model.predict(spec,'walsh_build')+self.model.predict(spec,'walsh_warm')if spec.walsh_work<=self.work_budget else float('inf')
        return ('walsh_transient',transient)if transient<exact else ('exact',exact)
    def _plan(self):
        t=perf_counter_ns();self.stats['plans']+=1
        avail=self.budget-self.metadata
        if avail<0:self._clear();self._bound_ok=False;return
        unit=self.model.unit;capacity=avail//unit
        # The DP table itself is subject to a conservative explicit work cap.
        # Large caps/layout counts can fall back to exact geometric solve,
        # not allocate an unbounded planning scratch table.
        estimate=(capacity+1)*max(1,len(self.specs))*192
        self.stats['peak_plan_work_model']=max(self.stats['peak_plan_work_model'],estimate)
        if estimate>self.work_budget:
            self.stats['plan_work_refused']+=1;self._clear();self.assignments={k:self._base(s)[0]for k,s in self.specs.items()};self.stats['plan_ns']+=perf_counter_ns()-t;return
        keys=sorted(self.specs);states={0:(0.,())}
        for key in keys:
            spec=self.specs[key];touch=self._touches(spec);base,base_cost=self._base(spec);exact=touch*base_cost;options=[(0,0.,base)]
            for backend,size,work in (('dense',spec.dense_bytes,spec.dense_work),('walsh',spec.walsh_bytes,spec.walsh_work)):
                if work>self.work_budget or size>avail:continue
                entry=self.entries.get(key);retained=entry is not None and entry[0]==backend
                cold=0. if retained else self.model.predict(spec,backend+'_build')
                gain=exact-(cold+touch*self.model.predict(spec,backend+'_warm'))
                if gain>0:
                    options.append((math.ceil(size/unit),gain,backend))
            nxt={}
            for c,(gain,path)in states.items():
                for size,value,backend in options:
                    total=c+size;v=gain+value
                    if total<=capacity and (total not in nxt or v>nxt[total][0]+1e-10):nxt[total]=(v,path+(backend,))
            states=_pareto(nxt);self.stats['peak_plan_states']=max(self.stats['peak_plan_states'],len(states))
        _,(gain,path)=max(states.items(),key=lambda cv:(cv[1][0],-cv[0]));new=dict(zip(keys,path,strict=True))
        self.stats['plan_switches']+=sum(k in self.assignments and self.assignments[k]!=v for k,v in new.items())
        for key,(backend,f)in tuple(self.entries.items()):
            if new.get(key)!=backend:self._drop(key)
        self.assignments=new;self.stats['plan_ns']+=perf_counter_ns()-t
        self.stats['peak_total_bytes']=max(self.stats['peak_total_bytes'],self.metadata+self.factor_bytes)
    def observe(self,issued,page_ids):
        """Request-side layout touches before any field recovery/outcome."""
        if not self.bound(issued)or self.flat or self.no_plan or not self.adapt:return
        for i in set(page_ids):
            if type(i)is int and 0<=i<len(issued.memory.pages):
                key=self.ordered_keys[i]
                if key in self.counts:self.counts[key]+=1.
        self.batches+=1.;self.steps+=1
        if self.adapt and self.steps%self.model.interval==0:
            self._plan()
            # Bounded decay retains recent workload evidence, not answers.
            self.counts={k:v*.5 for k,v in self.counts.items()};self.batches*=.5
    def decode(self,page):
        if not self._bound_ok:return None
        if self.flat:
            if page.geo!='flat':self.stats['refused']+=1;return None
            self.backend_stats['flat']['decodes']+=1
            return decode(page.slots,page.width,page.seed,page.geo,page.mode,page.payload)
        if page.geo=='flat':self.stats['refused']+=1;return None
        if self.no_plan:
            spec=Spec.from_page(page);backend,_=self._base(spec)
            self.backend_stats[backend]['decodes']+=1
            return self._transient(page,spec)if backend=='walsh_transient'else self._exact(page,spec)
        key=self.object_keys.get(id(page));spec=self.specs.get(key)
        if spec is None:self.stats['refused']+=1;return None
        backend=self.assignments.get(key,'exact');counter=self.backend_stats[backend];counter['decodes']+=1
        if backend=='exact':return self._exact(page,spec)
        if backend=='walsh_transient':return self._transient(page,spec)
        t=perf_counter_ns();entry=self.entries.get(key);f=None
        if entry is not None and entry[0]==backend:
            old=entry[1]
            if (old.key==key if backend=='dense'else old.layout.signature==key and old.intact()):f=old;counter['hits']+=1
            else:self._drop(key);counter['invalid']+=1
        if f is None:
            counter['misses']+=1
            work=spec.dense_work if backend=='dense'else spec.walsh_work
            self.stats['peak_factor_work_model']=max(self.stats['peak_factor_work_model'],work)
            if work<=self.work_budget:
                try:f=DenseFactor.build(page)if backend=='dense'else build_factor(Layout.from_page(page,True),PairCache(0))
                except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):f=None
                counter['builds']+=1
            else:counter['work_refused']+=1
            counter['build_ns']+=perf_counter_ns()-t
            if f is not None:
                if self.metadata+self.factor_bytes+f.bytes()<=self.budget:
                    self.entries[key]=(backend,f);self.factor_bytes+=f.bytes()
                    self.stats['peak_total_bytes']=max(self.stats['peak_total_bytes'],self.metadata+self.factor_bytes)
                else:counter['transient_only']+=1
        out=None
        if f is not None:
            try:out=decode_dense(page,f,key)if backend=='dense'else solve_page(page,f,'numpy')
            except (ValueError,TypeError,np.linalg.LinAlgError,AttributeError,OverflowError):out=None
        if out is not None:return out
        self._drop(key)
        counter['fallback']+=1;self.stats['fallbacks']+=1
        t=perf_counter_ns();out=self._exact(page,spec);self.stats['fallback_ns']+=perf_counter_ns()-t
        return out
    def _transient(self,page,spec):
        counter=self.backend_stats['walsh_transient'];t=perf_counter_ns()
        self.stats['peak_factor_work_model']=max(self.stats['peak_factor_work_model'],spec.walsh_work)
        if spec.walsh_work<=self.work_budget:
            counter['builds']+=1
            try:
                f=build_factor(Layout.from_page(page,True),PairCache(0))
                out=solve_page(page,f,'numpy')if f is not None else None
            except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError,AttributeError):out=None
            counter['build_ns']+=perf_counter_ns()-t
            if out is not None:return out
        else:counter['work_refused']+=1
        self.stats['fallbacks']+=1;counter['fallback']+=1
        t=perf_counter_ns();out=self._exact(page,spec);self.stats['fallback_ns']+=perf_counter_ns()-t
        return out
    def _exact(self,page,spec):
        if spec.dense_work>self.work_budget:self.stats['refused']+=1;return None
        return decode(page.slots,page.width,page.seed,page.geo,page.mode,page.payload)
    def accounting(self):
        return dict(self.stats,metadata_bytes=self.metadata,factor_bytes=self.factor_bytes,total_bytes=self.metadata+self.factor_bytes,budget=self.budget,work_budget=self.work_budget,
                    assigned=dict(Counter(self.assignments.values())),retained=dict(Counter(v[0]for v in self.entries.values())),backends={k:dict(v)for k,v in self.backend_stats.items()},adapt=self.adapt,no_plan=self.no_plan)
