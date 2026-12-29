"""Original source-scoped native writes; location witness separately registered."""
import scoped_writer as original
from scoped_writer import LiteralOccurrence
import event_source as es
class ScopedWriter(original.ScopedWriter):
 def __init__(self,core,events):
  super().__init__(core,events);self.context_receipts={}
  for e in events:
   r=es.context_receipt(e,LiteralOccurrence)
   if r is not None:self.registry.add(r);self.context_receipts[e.source_id]=r
