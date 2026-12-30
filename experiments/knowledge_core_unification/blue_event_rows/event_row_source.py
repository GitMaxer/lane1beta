"""Location-specific event scope, exact raw literal source and separate context witness."""
import role_source_panel as rp
import event_source as es
def scope(e):
 if type(e)is not es.EventSource or e.context is None:return None
 o=e.context
 if o.role!='event_context' or o.literal not in es.PLACES or e.raw[o.start:o.end].decode()!=o.literal or e.raw.count(o.literal.encode())!=1:return None
 return rp.SCOPE+'|event_location:'+o.literal
def receipt(e,o,LiteralOccurrence):
 s=scope(e)
 if s is None:return None
 rp.req(o in e.occurrences and e.raw[o.start:o.end].decode()==o.literal,'exact person source span')
 return LiteralOccurrence(s,e.source_id,e.revision,e.source_id+':'+o.role+':'+str(o.start),e.raw,o.start,o.end,o.role,rp.SOURCE_CLASS,o.literal)
def context_receipt(e,LiteralOccurrence):
 s=scope(e)
 if s is None:return None
 o=e.context
 return LiteralOccurrence(s,e.source_id,e.revision,e.source_id+':'+o.role+':'+str(o.start),e.raw,o.start,o.end,o.role,'place',o.literal)
