"""Current separately observed location qualifies row scope, no answer IDs."""
from pilot_scope import PilotScope
from types import MappingProxyType
class EventScope(PilotScope):
 def __init__(self,owner,registry,contexts,binding,capacity=128):
  if binding not in ('scope_only','event_geometry'):raise ValueError('fixed event mode')
  super().__init__(owner,registry,capacity=capacity)
  self.contexts=MappingProxyType(dict(contexts));self.binding=binding
  self.geometry_assignment='true';self.geometry_phase='fixed'
 def set_geometry_assignment(self,assignment,phase):
  if self.binding!='event_geometry' or (assignment,phase) not in (('swapped','train'),('true','eval')):raise ValueError('fixed training-only geometry assignment')
  self.geometry_assignment=assignment;self.geometry_phase=phase
 def current_event(self,receipt):
  if not self.registry.current(receipt):return False
  r=self.contexts.get(receipt.source_id)
  return r is not None and self.registry.current(r) and r.scope==receipt.scope and r.raw==receipt.raw and r.revision==receipt.revision and r.source_id==receipt.source_id
 def eligible_rows(self,owner,rows,receipt):
  self.check(owner)
  if not self.current_event(receipt):return ()
  return tuple(i for i in super().eligible_rows(owner,rows,receipt)if self.current_event(rows[i].receipt))
 def choose(self,owner,rows,receipt,q):
  self.check(owner)
  if not self.current_event(receipt):return 'REFUSE',None
  return super().choose(owner,rows,receipt,q)
