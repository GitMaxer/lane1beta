"""Bounded proof of the most recent actual committed source CAS.

Only the exclusive protected source gate issues this local object. Retains
no previous Atlas tree or raw values: exact prior state identity+seal, current
state ref, operation receipt digests and complete event closure. Dependent
lanes must either consume this exact sequential transition or fully rebuild.
No external authority or cross-process identity claim.
"""
from dataclasses import dataclass
from hashlib import sha256
from ..hkb.contract import encode,require

def journal_digest(journal,start,end):
 return sha256(encode([(op,sha256(raw).hexdigest()if op=='write'else raw)for op,raw in journal[start:end]])).hexdigest()
@dataclass(frozen=True,slots=True)
class Transition:
    gate:object
    prior_state_id:int
    prior_root:bytes
    prior_epoch:int
    prior_journal_len:int
    current_state:object
    current_root:bytes
    current_epoch:int
    current_journal_len:int
    journal_digest:str
    events:tuple
    writes:int
    def current(self):
        try:
            g=self.gate;o=g.owner;a=o._atlas
            return (g.transition is self and g.guard.current()and a._state is self.current_state
                and a._state.seal==self.current_root and a.epoch==self.current_epoch
                and len(o._journal)==self.current_journal_len and self.current_epoch==self.prior_epoch+self.writes
                and self.current_journal_len==self.prior_journal_len+self.writes
                and journal_digest(o._journal,self.prior_journal_len,self.current_journal_len)==self.journal_digest)
        except (ValueError,TypeError,AttributeError):return False

def issue(g,prior,start,events,writes):
    a=g.owner._atlas;j=g.owner._journal;n=len(j)
    require(type(writes)is int and 0<=writes<=64 and n==start+writes and a.epoch==prior.epoch+writes,'exact committed transition')
    return Transition(g,id(prior),prior.seal,prior.epoch,start,a._state,a._state.seal,a.epoch,n,journal_digest(j,start,n),tuple(sorted(events)),writes)
