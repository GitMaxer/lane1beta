"""Atomic current-generation batch playback of independent historical projection tickets."""
from __future__ import annotations
import numpy as np
from ..y305.gateway import Gateway,Ticket,ProjectionRead

class BatchGateway(Gateway):
    def read_many(self,tickets):
        """One source-current check at each boundary, shared rank products inside.

        Each result is still the exact ticket's requested tolerance and source
        identity. Exact-zero and low-coverage full-direct tickets preserve their
        own dense reduction order. No persistent authorization cache.
        """
        with self._lock:
            self._check();tickets=tuple(tickets)
            if not 1<=len(tickets)<=64:raise ValueError('batch ticket limit')
            uniq={};order=[]
            for t in tickets:
                if type(t) is not Ticket or t.root!=self._root or self._issued.get(id(t)) is not t or self._rank_ladder._issued.get(id(t.inner)) is not t.inner:raise ValueError('stale or foreign batch ticket')
                order.append(id(t));uniq[id(t)]=t.inner
            if sum(len(p.x) for p in uniq.values())>65536:raise ValueError('batch row limit')
            rank_groups={};fallback=[];out={}
            for key,p in uniq.items():
                if not p.groups:
                    out[key]=self._rank_ladder.read(p);continue
                out[key]=np.empty((len(p.x),self._rank_ladder.W.shape[1]),dtype='<f8')
                for j,idx,c in p.groups:rank_groups.setdefault(j,[]).append((key,idx,c))
                if p.fallback:fallback.append((key,p.fallback,p.x[list(p.fallback)]))
            def execute(items,W):
                if not items:return
                X=np.vstack([v[2] for v in items]);Y=X@W;off=0
                for key,idx,_ in items:
                    n=len(idx);out[key][list(idx)]=Y[off:off+n];off+=n
                assert off==len(Y)
            for j,items in rank_groups.items():execute(items,self._rank_ladder.projectors[j].T)
            execute(fallback,self._rank_ladder.W)
            # No partial returns if the underlying source epoch changed during products.
            self._check();values={}
            for key,p in uniq.items():
                y=out[key];y.flags.writeable=False;values[key]=ProjectionRead(y,p.rank,p.bound,p.atol)
            return tuple(values[k] for k in order)
