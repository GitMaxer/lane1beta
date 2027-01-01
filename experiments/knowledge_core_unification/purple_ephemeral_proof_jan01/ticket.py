"""One-use in-call proof handoff, never retained by geometry/source cache.
Only a successfully independent exact forward certificate can populate it.
"""
import weakref
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout,Q,work_model,Forward as OrdinaryForward
from ..purple_shared_basis_jan01.gate import Issued
from ..purple_hkb_delta_issuance_jan01.directory import seal
from ..purple_hkb_compact_issuance_jan01.accounting import heap

def snapshot(x):return (id(x),id(x.memory),id(x.root),id(x.pages),x.epoch,x.source_seal,x.generation)
def source_cut(x):
    # Exact same source identity, root/epoch and current owner guard as the
    # original Issued.current. Page.valid and original full M content proof
    # remain unchanged at reader entry and final issue.read_batch boundary.
    # This additional intra-call check is not an admission authority.
    try:
        g=x.gate;m=x.memory
        return type(x)is Issued and g.issued is x and g.pending is None and g.guard.current()and x.epoch==g.guard.epoch==m.epoch and m.owner is g.owner and m.policy==g.policy and m.pages is x.pages and m.generation==x.generation and x.source_seal==seal(x.root)and g._source_root is x.root and len(m._index)==x.count
    except (ValueError,TypeError,AttributeError):return False
def active(manager):
    r=getattr(manager,'ticket_anchor',None);x=r()if r is not None else None
    if type(x)is not Issued or not (x.current()if manager.ticket_mode=='strict'else source_cut(x)):return None
    z=snapshot(x)
    return z if z==manager.ticket_cut else None
def attach(manager,x):
    require(manager.ticket_anchor is None,'no overlapping proof scope')
    if type(x)is Issued and (x.current()if manager.ticket_mode=='strict'else source_cut(x)):manager.ticket_anchor=weakref.ref(x);manager.ticket_cut=snapshot(x)
def detach(manager):
    r=manager.ticket_active;t=r()if r is not None else None
    if t is not None:t.clear()
    manager.ticket_active=None;manager.ticket_anchor=None;manager.ticket_cut=None;manager.ticket_nonce+=1
_PROOF=object()
def proof_seal(scope,nonce,layout_pin,cut,x,y):
    # All fields are fixed canonical types/lengths. Hash only prevents
    # accidental/corrupted object reuse; exact x bytes comparison mandatory.
    return sha256(repr((scope,nonce,layout_pin,cut)).encode()+sha256(x).digest()+sha256(y).digest()).digest()
@dataclass(frozen=True,slots=True)
class Proof:
    x:bytes
    y:bytes
    seal:bytes
class Ticket:
    __slots__=('manager','scope','nonce','layout_pin','cut','proof','spent','work','__weakref__')
    def __init__(self,manager,l):
        manager.guard();r=manager.ticket_active;prior=r()if r is not None else None
        if prior is not None:prior.clear()
        manager.ticket_nonce+=1;self.manager=manager;self.scope=manager.calls;self.nonce=manager.ticket_nonce;self.layout_pin=l.pin();self.cut=manager.ticket_cut;self.proof=None;self.spent=False;self.work=0;manager.ticket_active=weakref.ref(self)
    def clear(self):self.proof=None;self.spent=True
    def context(self,l):
        m=self.manager
        return not self.spent and self.cut is not None and m.opened and not m.retired and m.ticket_active is not None and m.ticket_active()is self and self.scope==m.calls and self.nonce==m.ticket_nonce and l.pin()==self.layout_pin and active(m)==self.cut
    def issue(self,token,l,x,y,extra):
        # Caller has just proved exact Bx=y in independent Python. Ticket is
        # only an ephemeral transport of the result, never an authority.
        m=self.manager;s=m.common.stats;t=perf_counter_ns()
        try:
            require(token is _PROOF and self.context(l)and self.proof is None and type(x)is np.ndarray and x.dtype==np.int64 and x.shape==(l.r,)and type(y)is np.ndarray and y.dtype==np.int64 and y.shape==(l.width,)and np.all(x>=-Q)and np.all(x<=Q),'proof cut/vector refused')
            xb=x.astype('<i8',copy=False).tobytes();yb=y.astype('<i8',copy=False).tobytes();need=2*(len(xb)+len(yb))+heap((self.scope,self.nonce,self.layout_pin,self.cut))+4096;known=max(work_model(l),m.active_work)+extra+need;require(known<=m.work,'proof ticket transient cap');self.proof=Proof(xb,yb,proof_seal(self.scope,self.nonce,self.layout_pin,self.cut,xb,yb));self.work=need;s['ticket_issued']+=1;s['ticket_work_peak']=max(s['ticket_work_peak'],need);s['ticket_combined_work_peak']=max(s['ticket_combined_work_peak'],known);return True
        except (ValueError,TypeError,AttributeError,OverflowError):s['ticket_issue_refused']+=1;self.clear();return False
        finally:s['ticket_issue_ns']+=perf_counter_ns()-t
    def consume(self,l,x):
        m=self.manager;s=m.common.stats;t=perf_counter_ns()
        try:
            p=self.proof;require(self.context(l)and type(p)is Proof and type(x)is np.ndarray and x.dtype==np.int64 and x.shape==(l.r,)and len(p.x)==8*l.r and len(p.y)==8*l.width and p.seal==proof_seal(self.scope,self.nonce,self.layout_pin,self.cut,p.x,p.y)and x.astype('<i8',copy=False).tobytes()==p.x,'proof ticket not exact same vector/cut')
            y=np.frombuffer(p.y,dtype='<i8').astype(np.int64,copy=True);require(np.all(y>=-2*l.n*Q)and np.all(y<=2*l.n*Q),'proof ticket output bound');s['ticket_reused']+=1;return y
        except (ValueError,TypeError,AttributeError,OverflowError):s['ticket_consume_refused']+=1;return None
        finally:self.clear();s['ticket_consume_ns']+=perf_counter_ns()-t
class Forward(OrdinaryForward):
    def __init__(self,l,cache,ticket):super().__init__(l,cache);self.ticket=ticket
    def __matmul__(self,r):
        l=self.l
        try:
            self.cache.manager.guard();require(self.ticket.scope==self.cache.manager.calls and self.ticket.nonce==self.cache.manager.ticket_nonce,'expired paired proof scope');require(np.asarray(r).shape==(l.r,)and np.isfinite(r).all(),'exact residual vector');x=np.rint(np.asarray(r)*Q);require(np.max(np.abs(x),initial=0)<=Q and np.array_equal(x,np.asarray(r)*Q),'exact dyadic residual grid')
        except (ValueError,TypeError,AttributeError,OverflowError):self.ticket.clear();raise
        t=perf_counter_ns()
        # If no ticket yet (including source capture), ordinary forward
        # only. Any consume attempt burns existing proof even on mismatch.
        y=self.ticket.consume(l,x.astype(np.int64))if self.ticket.proof is not None else None
        if y is None:
            self.ticket.clear();self.cache.stats['ticket_forward_ordinary']+=1
            return super().__matmul__(r)
        self.cache.stats['forward_calls']+=1;self.cache.stats['forward_ns']+=perf_counter_ns()-t;return y.astype(float)/(Q*np.sqrt(l.width))
