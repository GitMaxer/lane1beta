"""Detached in-process observation chronology; no external authentication claim."""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
import hashlib,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'wave4')]
from context_evidence import Request,Witness,Decision

@dataclass(frozen=True)
class Fact:
    kind:str
    tick:int
    payload:tuple

@dataclass(frozen=True)
class Receipt:
    cursor:int
    previous:str
    digest:str
    fact:Fact

class PhysicalSource:
    """Trusted adapter for local observed stream. Consumers cannot issue receipts.
    This is not a network security primitive or a claim that observations are true.
    """
    def __init__(self):
        self._issued=[];self._last_tick=-1
    def observe(self,kind,tick,payload):
        if kind not in ('begin','relation','switch','query','sensor')or type(tick)is not int or tick<=self._last_tick or type(payload)is not tuple or len(self._issued)>=256:
            raise ValueError('invalid physical observation')
        f=Fact(kind,tick,payload);cursor=len(self._issued);previous=self._issued[-1].digest if cursor else 'genesis'
        digest=hashlib.sha256(json.dumps((cursor,previous,kind,tick,payload),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        r=Receipt(cursor,previous,digest,f);self._issued.append(r);self._last_tick=tick;return r
    def owns(self,r):
        return type(r)is Receipt and type(r.cursor)is int and 0<=r.cursor<len(self._issued)and self._issued[r.cursor]is r
    @property
    def latest(self):return self._issued[-1]if self._issued else None

class EpisodeJournal:
    """One explicitly selected source adapter, monotonic receipt chain.
    Off-branch, duplicated and stale receipts do not modify accepted chronology.
    """
    def __init__(self,source):
        if type(source)is not PhysicalSource:raise ValueError('exact source adapter')
        self.source=source;self.rows=[];self.current_boundary=None;self.segment=[];self.sensor_rows=[];self.previous_sensor=None;self.current_sensor=None;self.switch=None;self.closed=True
    def append(self,r):
        if not self.source.owns(r):raise ValueError('foreign or copied source receipt')
        if r.cursor!=len(self.rows)or r.previous!=(self.rows[-1].digest if self.rows else 'genesis'):
            raise ValueError('duplicate, delayed or gap in source receipts')
        f=r.fact;p=f.payload
        if f.kind=='begin':
            if len(p)!=1:raise ValueError('begin schema')
            self.current_boundary=r;self.segment=[];self.sensor_rows=[];self.current_sensor=p[0];self.previous_sensor=None;self.switch=None;self.closed=False
        elif f.kind=='switch':
            if self.closed or len(p)!=2:raise ValueError('switch schema/boundary')
            self.previous_sensor=self.current_sensor;self.current_sensor=p[1];self.current_boundary=r;self.segment=[];self.sensor_rows=[];self.switch=p[0]
        elif f.kind=='relation':
            if self.closed or len(p)!=3:raise ValueError('relation schema/boundary')
            self.segment.append(r)
        elif f.kind=='sensor':
            if self.closed or len(p)!=2:raise ValueError('sensor schema/boundary')
            self.sensor_rows.append(r)
        elif f.kind=='query':
            if self.closed or len(p)!=3:raise ValueError('query schema/boundary')
            self.closed=True
        self.rows.append(r)
    def authorize(self,q,handles):
        if not self.source.owns(q)or not self.rows or q is not self.rows[-1]or q is not self.source.latest or q.fact.kind!='query' or not self.closed:
            raise ValueError('query is not exact latest accepted physical boundary')
        if type(handles)is not tuple or len(handles)>8 or len(set(map(id,handles)))!=len(handles):raise ValueError('duplicate/unbounded handles')
        # No cherry-picking or omitted contradictory admitted observations:
        # exact chronological set of all relation records after last boundary.
        # Uniformly reject invalid supplied selections rather than ignoring them.
        if len(handles)!=len(self.segment)or any(a is not b for a,b in zip(handles,self.segment)):raise ValueError('witness selection not complete current source segment')
        raw_query,sensor,marker=q.fact.payload
        witness=tuple(Witness(r.digest,r.fact.tick,*r.fact.payload)for r in handles)
        return Request(raw_query,current_sensor=sensor,current_marker=marker,previous_sensor=self.previous_sensor,observed_prior_switch=self.switch,observed_witnesses=witness,query_tick=q.fact.tick)

def decide(model,journal,q,handles,arm):
    try:
        req=journal.authorize(q,handles)
        return model.decide(req,arm)
    except ValueError as e:return Decision(None,'lease_refusal:'+str(e))
