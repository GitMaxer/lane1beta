"""Extend explicit row eligibility by current ordered source-step witnesses."""
from pilot_scope import PilotScope
from types import MappingProxyType
class PathScope(PilotScope):
 def __init__(self,owner,registry,paths,binding,capacity=128):
  if binding not in ('static','position'):raise ValueError('fixed path mode')
  super().__init__(owner,registry,capacity=capacity)
  self.paths=MappingProxyType(dict(paths));self.binding=binding
 def current_path(self,receipt):
  if not self.registry.current(receipt):return False
  steps=self.paths.get(receipt.source_id,())
  return len(steps)==3 and all(self.registry.current(r) and r.scope==receipt.scope and r.raw==receipt.raw and r.revision==receipt.revision and r.source_id==receipt.source_id for r in steps)
 def eligible_rows(self,owner,rows,receipt):
  self.check(owner)
  if not self.current_path(receipt):return ()
  return tuple(i for i in super().eligible_rows(owner,rows,receipt)if self.current_path(rows[i].receipt))
 def choose(self,owner,rows,receipt,q):
  self.check(owner)
  if not self.current_path(receipt):return 'REFUSE',None
  return super().choose(owner,rows,receipt,q)
