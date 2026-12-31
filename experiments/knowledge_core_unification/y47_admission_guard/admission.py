"""Detached Y47 source admission reference, never installs a runtime hook.

A trusted owner-bound supplier must return the actual *current* source, fact,
row and query lease receipt at each boundary. An immutable proof is a snapshot,
not a permit. This strict companion does not qualify row-less initial training;
that needs a separate actual writer authority contract, not fabricated rows.
"""
from dataclasses import dataclass
import asyncio, os, threading, weakref
import torch

def require(p, message):
    if not p: raise RuntimeError(message)

def task():
    try: return asyncio.current_task()
    except RuntimeError: return None

def digest(s):
    return type(s) is str and len(s)==64 and all(c in '0123456789abcdef' for c in s)

def integer(x): return type(x) is int and 0<=x<2**63

@dataclass(frozen=True)
class Witness:
    source_id:str
    source_revision:int
    source_digest:str
    fact_digest:str
    fact_revision:int
    row_id:int
    row_revision:int
    row_digest:str
    query_lease:object
    current_source:bool
    current_fact:bool
    current_row:bool
    current_query_lease:bool
    onset:bool

def eligible(w):
    return (type(w) is Witness and type(w.source_id) is str and
            0<len(w.source_id)<=256 and integer(w.source_revision) and
            integer(w.fact_revision) and integer(w.row_id) and integer(w.row_revision)
            and all(digest(x) for x in (w.source_digest,w.fact_digest,w.row_digest))
            and w.query_lease is not None
            and all(x is True for x in (w.current_source,w.current_fact,w.current_row,
                                        w.current_query_lease,w.onset)))

def same(a,b):
    # Object identity of live query lease; equality of immutable provenance.
    return (eligible(a) and eligible(b) and a.query_lease is b.query_lease and
            (a.source_id,a.source_revision,a.source_digest,a.fact_digest,
             a.fact_revision,a.row_id,a.row_revision,a.row_digest)==
            (b.source_id,b.source_revision,b.source_digest,b.fact_digest,
             b.fact_revision,b.row_id,b.row_revision,b.row_digest))

@dataclass(frozen=True,eq=False)
class Stamp:
    hop:int
    purpose:str
    proof:Witness

class Lease:
    """Single synchronous/async owner transaction, explicit close, one-hop stamps.

    Only owner-held exact references can mint or redeem. The callback is trusted
    source authority (not inferred from a vector). A callback must be read-only;
    this detached reference cannot establish its actual native correctness.
    """
    def __init__(self, owner, query, query_lease, supplier):
        require(query_lease is not None,'exact transaction query lease required')
        self._query_lease=query_lease;self._entered=False
        require(callable(supplier),'current-source supplier required')
        self._owner=weakref.ref(owner); self._query=weakref.ref(query)
        self._supplier=supplier;self._pid=os.getpid();self._thread=threading.current_thread()
        self._task=task();self._closed=False;self._hop=-1;self._minted=set()
        self._outstanding=None;self._forward_proof=None;self._forward_gain=None;self._busy=False
    def _active(self,owner,query):
        return (not self._closed and not self._busy and os.getpid()==self._pid and
                threading.current_thread() is self._thread and task() is self._task and
                self._owner() is not None and owner is self._owner() and
                self._query() is not None and query is self._query())
    def _read(self):
        require(not self._busy,'nonreentrant current-source boundary')
        self._busy=True
        try:return self._supplier()
        finally:self._busy=False
    def close(self,owner,query):
        require(self._active(owner,query),'foreign or revoked owner')
        self._closed=True;self._outstanding=None;self._supplier=None;self._minted.clear();self._forward_proof=None;self._forward_gain=None;self._query_lease=None
    def __enter__(self):
        require(self._active(self._owner(),self._query()) and not self._entered,'foreign, revoked or nested owner scope');self._entered=True;return self
    def __exit__(self,typ,value,tb):
        if not self._closed:self.close(self._owner(),self._query())
    def issue(self,owner,query,hop,purpose):
        require(self._active(owner,query),'foreign or revoked owner')
        require(integer(hop) and purpose in ('forward','transpose'),'bounded same-hop purpose')
        require(self._outstanding is None,'unconsumed stamp')
        if hop>self._hop:
            require(purpose=='forward','forward must begin hop')
            self._hop=hop;self._minted.clear();self._forward_proof=None;self._forward_gain=None
        require(hop==self._hop and purpose not in self._minted,'stale or duplicate hop')
        require(purpose=='forward' or self._forward_proof is not None,'transpose requires successful same-hop forward')
        # Burn this use even if input currently unqualified or supplier raises.
        self._minted.add(purpose)
        w=self._read();require(self._active(owner,query) and eligible(w) and w.query_lease is self._query_lease,'missing or changed transaction source/fact/row/lease')
        require(purpose=='forward' or same(self._forward_proof,w),'transpose changed same-hop forward witness')
        self._outstanding=Stamp(hop,purpose,w);return self._outstanding
    def consume(self,owner,query,stamp,hop,purpose):
        # Foreign attempts do not consume owner's legitimate outstanding stamp.
        require(self._active(owner,query),'foreign or revoked owner')
        require(stamp is not None and stamp is self._outstanding and type(stamp)is Stamp,
                'stale, copied, duplicate or unissued stamp')
        # Burn owned stamp before any callback, including on mismatch/error.
        self._outstanding=None
        require(stamp.hop==hop==self._hop and stamp.purpose==purpose,'different hop or purpose')
        w=self._read()
        require(self._active(owner,query) and same(stamp.proof,w) and w.query_lease is self._query_lease,'revoked or changed current witness')
        require(purpose=='forward' or same(self._forward_proof,w),'transpose changed same-hop forward witness')
        if purpose=='forward':self._forward_proof=w
    def transform(self,owner,query,stamp,hop,purpose,vector,gain):
        """Strict detached operator: no mutation on refusal; exact stock at gain1."""
        require(type(gain) in (float,int) and 0<=gain<=1 and
                type(vector) is torch.Tensor and vector.dtype==torch.float32 and
                vector.ndim>=1 and vector.shape[-1]==516,'bounded gain and exact feature')
        self.consume(owner,query,stamp,hop,purpose)
        if purpose=='transpose':require(self._forward_gain is not None and float(gain)==self._forward_gain,'symmetric same-hop gain required')
        try:
            if gain==1:y=vector
            else:
                y=vector.clone();y[...,384:512]*=gain
        except BaseException:
            if purpose=='forward':self._forward_proof=None;self._forward_gain=None
            raise
        if purpose=='forward':self._forward_gain=float(gain)
        return y
