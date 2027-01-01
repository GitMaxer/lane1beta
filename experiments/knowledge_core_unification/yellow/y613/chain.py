"""One-use adjacent native post→pre capture contract, not reusable authority.
The caller must own one synchronous private loop with no intervening callback,
mutation, yield, environment switch, or source/owner transition. This helper
cannot detect arbitrary external writes without rehashing; it is not a cache API.
"""
from dataclasses import dataclass
from experiments.knowledge_core_unification.yellow.y485.online import digest

def require(ok,msg):
 if not ok:raise ValueError(msg)

def pin(x):return isinstance(x,str) and len(x)==64 and all(t in '0123456789abcdef' for t in x)

@dataclass(frozen=True)
class Boundary:
 owner_scope:int
 life_scope:int
 mutation_epoch:int
 plan_sha:str
 chain_sha:str
 next_tick:int
 source_pin:str
 h_sha:str
 owner_sha:str
 snapshot_sha:str
 rng_sha:str
 clock:tuple
 weight_sha:str
 source_unchanged:bool
 same_life:bool
 def validate(self):
  require(type(self.owner_scope) is int and type(self.life_scope) is int and type(self.mutation_epoch) is int and self.mutation_epoch>=0,'private same-stack owner scope and mutation epoch')
  require(all(pin(v) for v in (self.plan_sha,self.chain_sha,self.source_pin,self.h_sha,self.owner_sha,self.snapshot_sha,self.rng_sha,self.weight_sha)),'exact complete native owner/root/RNG/source pins')
  require(type(self.next_tick) is int and self.next_tick>=1 and tuple(self.clock)==(self.next_tick-1,)*2 and self.source_unchanged is True and self.same_life is True,'current actual clock and owner complement')
  return True
 def group(self):
  self.validate();return dict(sha=self.owner_sha,weight=self.weight_sha,rng=self.rng_sha,clock=self.clock,snapshot_sha=self.snapshot_sha,source_unchanged=self.source_unchanged,same_life=self.same_life)
 def receipt(self):
  self.validate();r=dict(mutation_epoch=self.mutation_epoch,plan_sha=self.plan_sha,chain_sha=self.chain_sha,next_tick=self.next_tick,source_pin=self.source_pin,h_sha=self.h_sha,group=self.group(),scope='same_stack_adjacent_post_pre',physical_authority=False);return dict(r,sha=digest(r))

class _OneUse:
 """Private in-loop handoff; invalidation on any callback/mutation/leave-stack.
 No live owner hash is recomputed by `consume`: safety depends on caller's
 synchronous no-write/no-callback interval. Never serialize the native snapshot,
 pointer identity or private token into a portable authorization.
 """
 def __init__(self,boundary,snapshot):
  boundary.validate();self._b=boundary;self._snapshot=snapshot;self._used=False
 def invalidate(self):
  self._used=True;self._snapshot=None
 def consume(self,*,owner_scope,life_scope,mutation_epoch,plan_sha,chain_sha,next_tick,source_pin,h_sha,observed_clock,inside_same_stack,no_intervening_callback_or_mutation):
  require(not self._used,'adjacent boundary already consumed or invalidated')
  # Consume even on failure; cannot retry an old boundary after a mismatch.
  self._used=True;b=self._b;snap=self._snapshot;self._snapshot=None
  require(inside_same_stack is True and no_intervening_callback_or_mutation is True,'private synchronous mutation-free adjacency required')
  require((owner_scope,life_scope,mutation_epoch,plan_sha,chain_sha,next_tick,source_pin,h_sha)==(b.owner_scope,b.life_scope,b.mutation_epoch,b.plan_sha,b.chain_sha,b.next_tick,b.source_pin,b.h_sha),'stale/wrong owner, epoch, current plan, ledger, source or clock')
  require(tuple(observed_clock)==b.clock,'actual live clock changed')
  return b,snap
