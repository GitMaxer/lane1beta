"""Independent typed receipt validators for explicit current source scope."""
from pilot_scope import LiteralOccurrence
def _base(person,witness):
 return (type(person)is LiteralOccurrence and type(witness)is LiteralOccurrence and person.source_class=='person' and person.role in ('giver','receiver') and witness.scope==person.scope and witness.raw==person.raw and witness.source_id==person.source_id and witness.revision==person.revision and (witness.end<=person.start or person.end<=witness.start))
def qualified_event(registry,person,witness):
 return (_base(person,witness) and witness.role=='event_context' and witness.source_class=='place' and witness.identity in ('north','south') and person.scope=='note_transfer_v1|event_location:'+witness.identity and person.raw.count(witness.identity.encode())==1 and registry.current(person) and registry.current(witness))
def qualified_path(registry,person,steps):
 if type(steps)is not tuple or len(steps)!=3:return False
 if not all(_base(person,r) and r.role=='step-'+str(i) and r.source_class=='relation_step' and r.identity in ('stamped','filed','sealed') and registry.current(r) and r.raw.count(r.identity.encode())==1 for i,r in enumerate(steps)):return False
 if len({r.identity for r in steps})!=3 or any(a.end>b.start for a,b in zip(steps,steps[1:])):return False
 return person.scope=='note_transfer_v1|route:'+'/'.join(r.identity for r in steps) and registry.current(person)
