"""Experimental strict data admission for frozen RFC28 ranking, detached only.

No changes to frozen ranking.py or historical experiment outputs. This companion
rejects ambiguous public index/trust inputs and returns independent receipt copies.
It does not authenticate external validator evidence or confer runtime authority.
"""
from __future__ import annotations
import copy,hashlib
from pathlib import Path
import numpy as np
import ranking as r
RANKING_SHA="829353e8709cfb5d4db44a9ebe2f2568f3732c36354dc17e68bfa13a8f0197b0"
r.need(hashlib.sha256(Path(r.__file__).read_bytes()).hexdigest()==RANKING_SHA,"exact frozen RFC28 ranking")

def exact_indices(values,size,*,length=None,unique=False):
    r.need(type(size)is int and size>0,"positive index domain")
    if isinstance(values,np.ndarray):
        r.need(values.ndim==1 and values.dtype.kind in "iu","explicit integer index array")
        a=values
    else:
        r.need(type(values)in (tuple,list,range)and all((type(v)is int or isinstance(v,np.integer))and not isinstance(v,(bool,np.bool_))for v in values),"explicit integer index sequence")
        # Range check before numpy conversion: oversized Python integers
        # and unsigned values must not silently wrap/truncate.
        r.need(all(0<=int(v)<size for v in values),"index bounds")
        a=np.asarray(values,dtype=np.int64)
    r.need(len(a)>0 and (length is None or len(a)==length)and bool(np.all((a>=0)&(a<size))),"integer index bounds/shape")
    q=np.asarray(a,dtype=np.int64)
    r.need(not unique or len(set(q.tolist()))==len(q),"unique index inventory")
    return q

class StrictRankShell(r.RankShell):
    """Same native-independent arithmetic for valid RFC28 index inventories."""
    def __init__(self,X,A,Y,priors):
        x=r.same_dose(X)
        a=exact_indices(A,len(x),length=r.ANCHORS,unique=True)
        super().__init__(x,a,Y,priors)
    def neighbors(self,indices,train):
        q=exact_indices(indices,len(self.X))
        t=exact_indices(train,r.ANCHORS,unique=True)
        return super().neighbors(q,t)
    def local(self,indices,train,m):
        q=exact_indices(indices,len(self.X))
        t=exact_indices(train,r.ANCHORS,unique=True)
        return super().local(q,t,m)
    def query(self,indices):
        return super().query(exact_indices(indices,len(self.X)))
    def record(self):
        # The base method exposes mutable calibration/fold objects. A caller
        # cannot change a future evidence record by mutating this returned copy.
        return copy.deepcopy(super().record())

def _query(q,goal,mode,*,size=None):
    r.need(type(q)is dict and mode in r.MODES and type(q.get("pred"))is dict and mode in q["pred"],"exact query/mode")
    e=r.distances(q["pred"][mode],goal)
    n=len(e);r.need(n>0,"nonempty score inventory")
    risk=np.asarray(q.get("risk"));near=np.asarray(q.get("nearest"));trust=np.asarray(q.get("trusted"))
    r.need(risk.shape==near.shape==trust.shape==(n,)and trust.dtype==np.dtype(bool),"exact vector shapes and boolean trust")
    r.need(risk.dtype.kind in "fiu"and near.dtype.kind in "fiu"and bool(np.isfinite(risk).all())and bool(np.isfinite(near).all())and bool((risk>=0).all())and bool((near>=0).all()),"finite nonnegative uncertainty")
    if size is not None:exact_indices(q.get("indices"),size,length=n,unique=True)
    return e

def strict_scores(q,goal,mode):
    _query(q,goal,mode)
    return r.scores(q,goal,mode)

def strict_choose(q,X,goal,mode,valid):
    x=r.same_dose(X)
    _query(q,goal,mode,size=len(x))
    r.need(type(valid)in (list,tuple),"explicit panel inventory")
    for v in valid:
        r.need(type(v)is dict and isinstance(v.get("qualified"),(bool,np.bool_))and "u" in v,"actual boolean panel status")
        # Coordinates only. This does not independently authenticate a claimed
        # panel effect, provenance, or that its evaluation was actually run.
        u=r.arr(v["u"],(r.D,))
        r.same_dose(np.asarray([u]))
    return r.choose(q,x,goal,mode,valid)
