"""Candidate source-scope boundary hardening; not active in native experiments."""
from event_row_scope import EventScope
from path_scope import PathScope
from contracts import qualified_event,qualified_path
class ValidatedEventScope(EventScope):
 def current_event(self,receipt):
  r=self.contexts.get(receipt.source_id)
  return qualified_event(self.registry,receipt,r)
class ValidatedPathScope(PathScope):
 def current_path(self,receipt):
  return qualified_path(self.registry,receipt,self.paths.get(receipt.source_id,()))
