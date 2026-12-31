"""Prospective negative source wrappers; only supplied source qualification."""
import panel as rp

TRAIN_SPECS=(('person','north archive','Leo','unknown_identity'),('context','west archive','Mia','unknown_context'),('ambiguous','north or east archive','Mia','ambiguous_context'),('conflict','reserve archive','Mia','witnessed'),('missing','reserve archive','Ada','witnessed'))
HELD_EXTRA=(('person_novel','north archive','Noah','unknown_identity'),('context_novel','south archive','Mia','unknown_context'),('ambiguous_novel','east or north archive','Mia','ambiguous_context'))

def expand(base):
 old=tuple(base());added=[]
 for name,c,identity,status in TRAIN_SPECS:
  for w in(0,1):added.append(rp._query(f'learn-neg-{name}-{w}',c,identity,'giver','partner','negative_train',w,status))
 for name,c,identity,status in HELD_EXTRA:added.append(rp._query(f'held-neg-{name}',c,identity,'giver','partner','negative_held',2,status))
 q=old+tuple(added);rp.req(len({x.raw for x in q})==len(q)and len({x.source_id for x in q})==len(q),'unique added source declarations')
 return q
