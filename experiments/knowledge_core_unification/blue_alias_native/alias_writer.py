"""Keep native scoped batch arithmetic and exact literal registry unchanged."""
import scoped_writer as original
from alias_scope import AliasScope
class ScopedWriter(original.ScopedWriter):
 def __init__(self,core,events,ledger):
  super().__init__(core,events)
  self.scope.close()
  self.scope=AliasScope(self.ro,self.registry,ledger,capacity=128);self.ledger=ledger
