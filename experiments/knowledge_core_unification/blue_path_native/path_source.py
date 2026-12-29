"""Observed ordered relation step spans, source identity remains exact literal."""
from dataclasses import dataclass
import role_source_panel as rp
STEPS=('stamped','filed','sealed')
PATHS=((0,1,2),(1,2,0))
@dataclass(frozen=True)
class PathSource(rp.SourceEvent):
 steps:tuple=()
def event(sid,split,template,giver,receiver,asked,path):
 words=[STEPS[i]for i in path]
 if template==0:
  sentence=f'{giver} gave a note to {receiver}. It was '+ ' then '.join(words)+'.'
  query=f' What route code did the {asked} use?'
 elif template==1:
  sentence=f'A letter went from {giver} to {receiver}. It was '+', '.join(words)+'.'
  query=' State the '+('sender'if asked=='giver'else'recipient')+' route code.'
 elif template==2:
  sentence=f'{receiver} was handed a message by {giver}. It was '+', then '.join(words)+'.'
  query=f' Identify the route code of the {asked}.'
 else:raise ValueError('fixed source template')
 raw=(sentence+query).encode()
 return PathSource(sid,0,raw,split,template,asked,(rp.span(raw,giver,'giver'),rp.span(raw,receiver,'receiver')),'witnessed',tuple(rp.span(raw,w,'step-'+str(i))for i,w in enumerate(words)))
def scope(e):
 if type(e)is not PathSource or len(e.steps)!=3:return None
 if [x.role for x in e.steps]!=['step-0','step-1','step-2'] or len({x.literal for x in e.steps})!=3:return None
 if any(x.literal not in STEPS or e.raw[x.start:x.end].decode()!=x.literal for x in e.steps):return None
 if any(a.end>b.start for a,b in zip(e.steps,e.steps[1:])):return None
 return rp.SCOPE+'|route:'+'/'.join(x.literal for x in e.steps)
def receipt(event,occ,LiteralOccurrence):
 s=scope(event)
 if s is None:return None
 rp.req(occ in event.occurrences and event.raw[occ.start:occ.end].decode()==occ.literal,'exact observed literal span')
 return LiteralOccurrence(s,event.source_id,event.revision,event.source_id+':'+occ.role+':'+str(occ.start),event.raw,occ.start,occ.end,occ.role,rp.SOURCE_CLASS,occ.literal)
def step_receipts(e,LiteralOccurrence):
 s=scope(e)
 if s is None:return ()
 return tuple(LiteralOccurrence(s,e.source_id,e.revision,e.source_id+':'+o.role+':'+str(o.start),e.raw,o.start,o.end,o.role,'relation_step',o.literal)for o in e.steps)
