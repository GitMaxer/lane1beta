"""P369: a fail-closed, owner-local HMT geometry transaction.
This is a research-side admission layer, not a process security boundary or
proof that token identities assert true semantic knowledge. It accepts actual
encoder address rows, never arbitrary caller-supplied contrast arrays. Caller
must hold paused/exclusive access to the encoder and physiology owner.
"""
from dataclasses import dataclass,fields,is_dataclass
from hashlib import sha256
import json,threading
import numpy as np
from ziwago.core import adaptive_harmonic_morphogenesis as h


def _feed(d,v):
 def put(b):d.update(len(b).to_bytes(8,'big'));d.update(b)
 if isinstance(v,np.ndarray):
  put(b'array');put(v.dtype.str.encode());put(json.dumps(v.shape).encode());put(np.ascontiguousarray(v).tobytes())
 elif is_dataclass(v):
  put(type(v).__name__.encode());
  for f in fields(v):put(f.name.encode());_feed(d,getattr(v,f.name))
 elif isinstance(v,(tuple,list)):
  put(b'seq');put(str(len(v)).encode())
  for x in v:_feed(d,x)
 elif v is None or type(v) in (str,int,float,bool):put(json.dumps(v,allow_nan=False,separators=(',',':')).encode())
 else:raise TypeError(f'unsupported receipt value {type(v).__name__}')
def pin(v):
 d=sha256(b'P369 geometry transaction v1\0');_feed(d,v);return d.hexdigest()

def _panels(value):
 if type(value) not in (tuple,list) or len(value)!=3:raise ValueError('fit/held/protected panels required')
 p=tuple(tuple(tuple(t) for t in group) for group in value)
 seen=set()
 for group in p:
  if not group or len(group)>4096:raise ValueError('bounded nonempty panels')
  for triple in group:
   if len(triple)!=3 or any(type(i) is not int or i<0 for i in triple) or len(set(triple))!=3:raise ValueError('three distinct canonical token IDs')
   # Strict disjoint actual token identity, not merely differently named triples.
   if seen.intersection(triple):raise ValueError('source IDs overlap within/across panels')
   seen.update(triple)
 return p

@dataclass(frozen=True)
class Ticket:
 generation:int
 state_pin:str
 source_pin:str
 chemistry_pin:str
 proposal_pin:str
 selected:tuple[int,...]

class Session:
 """Single owner, monotonic generation, one pending morphology transaction.
 The held state is copied out as a research result; future tampering of its
 NumPy storage is detected before any new transaction. Native owner's own
 physiology and training writes are never modified by this class.
 """
 def __init__(self,encoder,physiology,mapping,owner_id,state):
  self._encoder=encoder;self._phys=physiology;self._mapping=tuple(mapping);self._owner=owner_id;self._lock=threading.RLock()
  c=self._chem();h._same_clock(state,c);self._state=state;self._state_pin=pin(state);self._generation=0;self._pending=None
 @property
 def generation(self):return self._generation
 def snapshot(self):
  with self._lock:self._verify_state();return self._state
 def _verify_state(self):
  if pin(self._state)!=self._state_pin:raise ValueError('mutated resonance state')
 def _chem(self):return h.capture_native_chemistry(self._phys,self._mapping,owner_id=self._owner)
 def _capture(self,ids,c):
  out=[]
  for group,label in zip(ids,('fit','held','protected')):
   flat=tuple(i for t in group for i in t);table=self._encoder.compile_harmonic_microzones(flat,dtype=np.float64)
   if tuple(table.token_ids)!=flat:raise ValueError('encoder changed token provenance')
   bins=np.array(table.bins,copy=True).reshape(len(group),3,8,5)
   out.append(h.ContrastBatch(tuple(f'{label}:{i}:{j}:{k}'for i,j,k in group),self._owner,(c.tick,)*len(group),bins[:,0],bins[:,1],bins[:,2],np.ones((len(group),8),bool)))
  if self._chem()!=c:raise ValueError('owner chemistry/clock changed during evidence capture')
  return tuple(out)
 def prepare(self,panels,*,policy=h.MorphPolicy()):
  with self._lock:
   self._verify_state()
   if self._pending is not None:raise ValueError('pending geometry transaction')
   ids=_panels(panels);c=self._chem();h._same_clock(self._state,c);rows=self._capture(ids,c)
   proposal=h.propose_morphogenesis(self._state.geometry,*rows,c,policy=policy)
   ticket=Ticket(self._generation,self._state_pin,pin(rows),pin(c),pin(proposal),proposal.selected)
   self._pending=(ticket,ids,c,proposal);return ticket
 def abort(self,ticket):
  with self._lock:
   if self._pending is None or ticket is not self._pending[0]:raise ValueError('stale or foreign geometry ticket')
   self._pending=None
 def commit(self,ticket,*,max_omitted_error=0.):
  with self._lock:
   if self._pending is None or ticket is not self._pending[0]:raise ValueError('stale or foreign geometry ticket')
   _,ids,c,proposal=self._pending
   # A failed attempt consumes only its ticket, never alters M or Θ.
   self._pending=None
   self._verify_state()
   if self._generation!=ticket.generation or self._state_pin!=ticket.state_pin:raise ValueError('changed geometry generation')
   actual=self._chem()
   if actual!=c or pin(actual)!=ticket.chemistry_pin:raise ValueError('changed native chemistry/clock')
   rows=self._capture(ids,actual)
   if pin(rows)!=ticket.source_pin or pin(proposal)!=ticket.proposal_pin:raise ValueError('changed source evidence/proposal')
   # Revalidate content against original fit-only and blind retention gates,
   # including all native evidence and the current exact chemistry.
   again=h.propose_morphogenesis(self._state.geometry,*rows,actual,policy=proposal.policy)
   if pin(again)!=ticket.proposal_pin:raise ValueError('proposal no longer reproduced')
   new,receipt=h.commit_morphogenesis(self._state,again,max_omitted_error=max_omitted_error)
   if self._chem()!=actual:raise ValueError('owner advanced during migration')
   next_pin=pin(new)
   self._state=new;self._state_pin=next_pin;self._generation+=1;return new,receipt
