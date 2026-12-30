"""HMCE2 W2: independent, calibrated multimodal charts; no authority or native writes.

A prediction is never a witnessed fact. The source group and externally
annotated labels are used for learning/calibration, never as input features.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re
import unicodedata
from typing import Any

import numpy as np

from classifier import LABELS, AXES

SCHEMA="hmce2:multimodal:v2"
D=64
# Exact dimensions and conversion factors. Numeric values remain separately
# accessible with the original unit; no incompatible-unit distance.
UNITS={"m":("length",1.), "cm":("length",.01), "mm":("length",.001),
       "s":("time",1.),"ms":("time",.001),"kg":("mass",1.),"g":("mass",.001),
       "K":("temperature",1.),"V":("voltage",1.),"mV":("voltage",.001)}

def digest(x):
    return sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def bounded_string(x):
    if type(x) is not str or not 1<=len(x.encode("utf8"))<=256:
        raise ValueError("invalid bounded string")
    return x

def number(x):
    if type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e12:
        raise ValueError("finite bounded number required")
    return float(x)

def array(xs,n=None):
    if type(xs) is not tuple or not 1<=len(xs)<=256 or (n is not None and len(xs)!=n):
        raise ValueError("invalid feature shape")
    return np.array([number(x) for x in xs],np.float64)

def pad(x):
    x=np.asarray(x,np.float64)
    if x.ndim!=1 or len(x)>D or not np.isfinite(x).all():
        raise ValueError("invalid computed features")
    z=np.zeros(D,np.float64);z[:len(x)]=x
    return z

@dataclass(frozen=True)
class View:
    """Raw typed payload; don't encode source IDs, split or target label."""
    kind: str
    payload: tuple

    def feature(self):
        if type(self.payload) is not tuple:raise ValueError("immutable tuple payload")
        p=self.payload;k=self.kind
        if k=="text":
            if len(p)!=1 or type(p[0]) is not str or not 1<=len(p[0].encode("utf8"))<=8192:
                raise ValueError("invalid UTF8 text")
            words=re.findall(r"\w+|[^\w\s]",unicodedata.normalize("NFC",p[0]).casefold())
            feats=Counter(["w:"+w for w in words]+["b:"+a+"/"+b for a,b in zip(words,words[1:])])
            for w in words:
                if len(w)>=4:
                    z="^"+w+"$"
                    feats.update("c:"+z[i:i+3] for i in range(len(z)-2))
            v=np.zeros(D)
            for f,count in feats.items():
                h=sha256(f.encode()).digest()
                v[int.from_bytes(h[:4],"big")%D]+= (1 if h[4]&1 else -1)*math.sqrt(count)
            n=np.linalg.norm(v)
            return "text",v/max(1.,n)
        if k=="sensor":
            # 64 actually measured values; no category metadata in the vector.
            return "sensor",array(p,D)
        if k=="quantity":
            if len(p)!=3 or type(p[1]) is not str or p[1] not in UNITS:
                raise ValueError("value, known unit, nonnegative uncertainty")
            v,u,unc=p;v,unc=number(v),number(unc)
            if unc<0:raise ValueError("negative uncertainty")
            dim,f=UNITS[u];v*=f;unc*=f
            if dim=="temperature" and v-unc<0:raise ValueError("negative Kelvin interval")
            # Preserve sign, scale, interval and relative uncertainty; charts
            # never mix length/time/mass/voltage. Original units stay in payload.
            # Use these fixed physical descriptors, without invented 64 values.
            signed=lambda x: math.copysign(math.log1p(abs(x)),x)
            return "quantity:"+dim,pad([signed(v),signed(v-unc),signed(v+unc),
                    math.log1p(unc),unc/max(1e-9,1+abs(v)),math.tanh(v)])
        if k=="relation":
            # Two ordered observed vectors, no opaque identity, no target IDs.
            if len(p)!=2:raise ValueError("ordered relation pair")
            a,b=array(p[0],32),array(p[1],32)
            return "relation",np.concatenate([a,b])
        if k=="trajectory":
            # Irregular sample times in s; relative starting time for invariance.
            if len(p)!=2:raise ValueError("time series")
            t,v=array(p[0]),array(p[1])
            if len(t)<3 or t.shape!=v.shape or not np.all(np.diff(t)>0):
                raise ValueError("strict chronological samples")
            t=t-t[0];duration=t[-1]
            if duration<1e-6:raise ValueError("duration too small")
            z=np.interp(np.linspace(0,duration,32),t,v)
            # Absolute values + direction/time-sensitive slopes.
            rates=np.diff(z)/(duration/31)
            return "trajectory",np.r_[z,rates,math.log1p(duration)]
        raise ValueError("unsupported modality")

    @property
    def pin(self):
        self.feature()
        return digest([SCHEMA,self.kind,self.payload])

@dataclass(frozen=True)
class Record:
    source: str
    group: str
    revision: int
    split: str  # three disjoint provenance splits
    view: View
    labels: tuple[tuple[str,int],...]

    def validate(self):
        bounded_string(self.source);bounded_string(self.group)
        if type(self.revision) is not int or self.revision<0 or self.split not in ("fit","select","cal"):
            raise ValueError("revision or split")
        if type(self.view) is not View:raise ValueError("view")
        self.view.feature()
        if type(self.labels) is not tuple or not 1<=len(self.labels)<=64:
            raise ValueError("labels")
        for a in self.labels:
            if type(a) is not tuple or len(a)!=2 or a[0] not in LABELS or type(a[1]) is not int or a[1] not in ((-1,0,1) if self.split=="cal" else (-1,1)):
                raise ValueError("explicit signed label; 0=calibration withhold")
        if len(dict(self.labels))!=len(self.labels):raise ValueError("duplicate annotation")

    @property
    def pin(self):
        return digest([self.source,self.group,self.revision,self.split,self.view.pin,sorted(self.labels)])

@dataclass(frozen=True)
class Candidate:
    label: str
    status: str
    margin: float
    distance: float | None
    charts: tuple[str,...]
    view_pins: tuple[str,...]
    @property
    def sign(self):
        return 1 if self.status=="positive_proposal" else -1 if self.status=="negative_proposal" else 0

def unknown(label,status="unknown"):
    return Candidate(label,status,0.,None,(),())

class Channel:
    """Fit-only feature rank, independent select split, separate selective CAL.

    The compact chart selects 8/16/32/64 coordinates; dense arm always 64.
    Every arm sees identical raw evidence; no use of target IDs at inference.
    """
    def __init__(self,mod,label,records,mode="adaptive"):
        self.mod,self.label,self.ready=mod,label,False
        self.mode=mode;self.thresholds={};self.width=0
        rs=sorted(records,key=lambda r:r.source)
        self.pin=digest([SCHEMA,mod,label,mode,[r.pin for r in rs]])
        signs=defaultdict(set);self.withhold=set()
        for r in rs:
            y=dict(r.labels)[label]
            if y:signs[r.view.pin].add(y)
            else:self.withhold.add(r.view.pin)
        self.conflicts={p for p,ss in signs.items() if len(ss)>1}
        def observations(split):
            return [(r,r.view.feature()[1],dict(r.labels)[label]) for r in rs
                    if r.split==split and r.view.pin not in self.conflicts
                    and (split=="cal" or r.view.pin not in self.withhold)]
        fit,sel,cal=(observations(x) for x in ("fit","select","cal"))
        if any(len({r.group for r,x,y in q if y==s})<minimum
               for q,minimum in ((fit,4),(sel,2),(cal,2)) for s in (-1,1)):
            return
        x=np.stack([x for r,x,y in fit]);y=np.array([y for r,x,y in fit],np.float64)
        gs=Counter(r.group for r,_,_ in fit);w=np.array([1/gs[r.group] for r,_,_ in fit])
        w*=len(w)/w.sum()
        mu=np.average(x,axis=0,weights=w)
        sigma=np.sqrt(np.average((x-mu)**2,axis=0,weights=w))
        # Nonzero floor prevents nearly constant dimensions dominating.
        floor=max(.02,float(np.median(sigma[sigma>1e-9]))*.1 if np.any(sigma>1e-9) else .02)
        sigma=np.maximum(sigma,floor)
        z=(x-mu)/sigma
        yy=y-np.average(y,weights=w)
        priority=np.argsort(-np.abs((z*w[:,None]).T@yy),kind="stable")
        models=[]
        for k in ((64,) if mode=="dense" else (8,16,32,64)):
            idx=priority[:k]
            a=z[:,idx]
            intercept=float(np.average(y,weights=w))
            coef=np.linalg.solve((a*w[:,None]).T@a+np.eye(k)*2.,(a*w[:,None]).T@(y-intercept))
            loss_by_group=defaultdict(list)
            for r,v,t in sel:
                m=float(((v-mu)/sigma)[idx]@coef+intercept)
                loss_by_group[r.group].append((m-t)**2)
            loss=float(np.mean([np.mean(v) for v in loss_by_group.values()]))
            models.append((loss,k,idx,coef,intercept))
        best=min(row[0] for row in models)
        # 3% validation tolerance is fixed, not test-tuned.
        chosen=min((r for r in models if r[0]<=best*1.03+1e-9),key=lambda r:r[1])
        self.select_losses=tuple((k,l) for l,k,*_ in models)
        _,self.width,self.idx,self.coef,self.bias=chosen
        self.mu=mu[self.idx];self.sigma=sigma[self.idx]
        self.train=z[:,self.idx];self.groups=tuple(r.group for r,_,_ in fit)
        self.max_norm=float(np.max(np.linalg.norm(z,axis=1)/math.sqrt(D)))
        # Retain lightweight full-space range detector: sparse charts should
        # not accept arbitrary out-of-distribution omitted coordinates.
        self.full_mu,self.full_sigma=mu,sigma
        scored=[]
        for r,v,t in cal:
            m,d=self.score(v)
            scored.append((r.group,t,m,d))
        # distance includes full-space standardized excursion + independent
        # second-nearest fit group on selected coordinates.
        radii=sorted({d for _,y,m,d in scored if y})
        for s in (-1,1):
            best=None
            for threshold in (.05,.1,.2,.35,.5,.75,1.):
                for radius in radii:
                    a=[(g,y) for g,y,m,d in scored if s*m>=threshold and d<=radius]
                    correct={g for g,y in a if y==s}
                    if len(correct)<2 or any(y!=s for _,y in a):continue
                    key=(len(correct),threshold,-radius)
                    if best is None or key>best[0]:best=(key,(threshold,radius))
            if best:self.thresholds[s]=best[1]
        self.ready=bool(self.thresholds)

    def score(self,x):
        z=(x[self.idx]-self.mu)/self.sigma
        m=float(z@self.coef+self.bias)
        distances=np.sqrt(np.mean((self.train-z)**2,axis=1))
        by_group={}
        for g,d in zip(self.groups,distances):
            by_group[g]=min(by_group.get(g,math.inf),float(d))
        local=sorted(by_group.values())[1]
        excursion=float(np.linalg.norm((x-self.full_mu)/self.full_sigma)/math.sqrt(D))
        d=max(local,excursion/max(self.max_norm,1e-9))
        return m,d

    def predict(self,view,features):
        if view.pin in self.conflicts:return Candidate(self.label,"conflict",0.,None,(self.pin,),(view.pin,))
        if view.pin in self.withhold or not self.ready:return unknown(self.label)
        m,d=self.score(features);s=1 if m>0 else -1;t=self.thresholds.get(s)
        st="unknown"
        if t and s*m>=t[0] and d<=t[1]:
            st="positive_proposal" if s==1 else "negative_proposal"
        return Candidate(self.label,st,m,d,(self.pin,),(view.pin,))

@dataclass(frozen=True)
class Packet:
    """Explicit occurrence scope; multiple view descriptions from caller.
    Distinct sources are not authenticated or promoted to observed truth."""
    scope: str
    occurrence: str
    views: tuple[View,...]

    def validate(self):
        bounded_string(self.scope);bounded_string(self.occurrence)
        if type(self.views) is not tuple or not 1<=len(self.views)<=8 or any(type(v) is not View for v in self.views):
            raise ValueError("bounded multimodal packet")
        if len({v.pin for v in self.views})!=len(self.views):raise ValueError("duplicate input view")

    @property
    def pin(self):
        self.validate();return digest([SCHEMA,self.scope,self.occurrence,[v.pin for v in self.views]])

@dataclass(frozen=True)
class Receipt:
    packet_pin:str
    model_pin:str
    cells:tuple[Candidate,...]
    views:tuple[tuple[str,tuple[Candidate,...]],...]
    authority:bool=False
    execution_permitted:bool=False
    def field(self):
        return np.array([c.sign for c in self.cells],np.float32).reshape(8,8),np.array([bool(c.sign) for c in self.cells]).reshape(8,8)
    def lacunae(self):
        return tuple(c.label for c in self.cells if c.status=="unknown")

class TypingCore:
    def __init__(self,records=(),*,mode="adaptive",cap=8192):
        if mode not in ("adaptive","dense") or type(cap) is not int or not 1<=cap<=65536:raise ValueError("config")
        self.mode,self.cap=mode,cap
        self._active={};self._heads={};self._groups={};self._channels={}
        # Stage an initial batch in one transaction to avoid O(n²) fitting.
        for r in records:self._stage_initial(r)
        self._channels=self._build(self._active)
    def _stage_initial(self,r):
        if type(r) is not Record:raise TypeError("record")
        r.validate()
        if r.source in self._heads or r.revision!=0 or len(self._heads)>=self.cap:raise ValueError("duplicate or bounded source")
        if self._groups.get(r.group,r.split)!=r.split:raise ValueError("group leakage")
        self._groups[r.group]=r.split;self._active[r.source]=r
        self._heads[r.source]=(0,r.pin,r.group,r.split)
    def _build(self,active,keys=None):
        buckets=defaultdict(list)
        for r in active.values():
            mod,_=r.view.feature()
            for l,y in r.labels:
                if keys is None or (mod,l) in keys:buckets[mod,l].append(r)
        return {key:Channel(*key,rows,self.mode) for key,rows in buckets.items()}
    @property
    def pin(self):
        return digest([SCHEMA,self.mode,sorted(self._heads.items()),sorted((list(k),v.pin) for k,v in self._channels.items())])
    def _commit(self,source,new,head,groups):
        old=self._active.get(source);keys=set()
        for r in (old,new):
            if r:keys.update((r.view.feature()[0],l) for l,y in r.labels)
        active=dict(self._active);heads=dict(self._heads);heads[source]=head
        if new:active[source]=new
        else:del active[source]
        channels={k:v for k,v in self._channels.items() if k not in keys}
        channels.update(self._build(active,keys))
        self._active,self._heads,self._groups,self._channels=active,heads,groups,channels
    def observe(self,r):
        if type(r) is not Record:raise TypeError("record")
        r.validate();prev=self._heads.get(r.source)
        if prev:
            if (r.group,r.split)!=prev[2:]:raise ValueError("source group/split immutable")
            if r.revision==prev[0] and r.pin==prev[1] and r.source in self._active:return
            if r.revision!=prev[0]+1:raise ValueError("revision")
        elif r.revision!=0 or len(self._heads)>=self.cap:raise ValueError("initial revision/cap")
        if self._groups.get(r.group,r.split)!=r.split:raise ValueError("group leakage")
        groups=dict(self._groups);groups[r.group]=r.split
        self._commit(r.source,r,(r.revision,r.pin,r.group,r.split),groups)
    def retract(self,source,revision):
        old=self._active.get(source)
        if old is None or type(revision) is not int or revision!=old.revision+1:raise ValueError("retraction")
        self._commit(source,None,(revision,"retracted",old.group,old.split),dict(self._groups))
    def predict(self,packet):
        if type(packet) is not Packet:raise TypeError("packet")
        packet.validate();rows=[]
        for v in packet.views:
            mod,x=v.feature()
            rows.append((v.pin,tuple(self._channels[mod,l].predict(v,x) if (mod,l) in self._channels else unknown(l) for l in LABELS)))
        aggregate=[]
        for i,l in enumerate(LABELS):
            cells=[r[1][i] for r in rows];signs={c.sign for c in cells if c.sign}
            if len(signs)>1 or any(c.status=="conflict" for c in cells):
                aggregate.append(Candidate(l,"conflict",0.,None,tuple(sorted({p for c in cells for p in c.charts})),tuple(sorted({p for c in cells for p in c.view_pins}))))
            elif signs:
                s=next(iter(signs));accepted=[c for c in cells if c.sign==s]
                # Don't average incompatible scales: sign agreement plus weakest
                # admitted margin/distance only as diagnostics, NOT probability.
                aggregate.append(Candidate(l,"positive_proposal" if s==1 else "negative_proposal",
                    s*min(abs(c.margin) for c in accepted),max(c.distance for c in accepted),
                    tuple(sorted({p for c in accepted for p in c.charts})),tuple(sorted({p for c in accepted for p in c.view_pins}))))
            else:aggregate.append(unknown(l))
        return Receipt(packet.pin,self.pin,tuple(aggregate),tuple(rows))
    def current(self,packet,receipt):
        return type(receipt) is Receipt and receipt==self.predict(packet)
