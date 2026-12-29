"""Fresh independently witnessed two-event source observations, no answer IDs."""
from dataclasses import dataclass
import role_source_panel as rp
@dataclass(frozen=True)
class EventSource(rp.SourceEvent):
 context:object=None
PLACES=('north','south')
def event(sid,split,template,giver,receiver,asked,place):
 rp.req(place in PLACES,'known observed location')
 if template==0:
  sentence=f'At the {place} hall, {giver} gave a note to {receiver}.'
  question=f' What badge color did the {asked} wear?'
 elif template==1:
  sentence=f'In the {place} hall, a letter went from {giver} to {receiver}.'
  question=' State the '+('sender'if asked=='giver'else'recipient')+' badge color.'
 elif template==2:
  sentence=f'Inside the {place} hall, {receiver} was handed a message by {giver}.'
  question=f' Identify the badge color of the {asked}.'
 else:raise ValueError('fixed source template')
 raw=(sentence+question).encode()
 return EventSource(sid,0,raw,split,template,asked,(rp.span(raw,giver,'giver'),rp.span(raw,receiver,'receiver')),'witnessed',rp.span(raw,place,'event_context'))
def context_receipt(e,LiteralOccurrence):
 if type(e)is not EventSource or e.context is None:return None
 o=e.context;rp.req(o.role=='event_context'and o.literal in PLACES and e.raw[o.start:o.end].decode()==o.literal,'actual location witness')
 return LiteralOccurrence(rp.SCOPE,e.source_id,e.revision,e.source_id+':event_context:'+str(o.start),e.raw,o.start,o.end,o.role,'place',o.literal)
