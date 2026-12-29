"""Research scope extension: current literal witness and immutable canonical key."""
from pilot_scope import PilotScope,PoleRow
from alias_ledger import Ledger,req
class AliasScope(PilotScope):
 def __init__(self,owner,registry,ledger,capacity=128):
  req(type(ledger)is Ledger,'exact immutable ledger')
  super().__init__(owner,registry,capacity=capacity);self.ledger=ledger
 def canonical_key(self,r):
  return self.ledger.key(r)if self.registry.current(r)else None
 def eligible_rows(self,owner,rows,receipt):
  self.check(owner);k=self.canonical_key(receipt)
  if k is None:return ()
  req(type(rows)is tuple and len(rows)<=self.capacity and all(type(r)is PoleRow for r in rows),'canonical sidecar')
  return tuple(i for i,row in enumerate(rows)if self.canonical_key(row.receipt)==k)
