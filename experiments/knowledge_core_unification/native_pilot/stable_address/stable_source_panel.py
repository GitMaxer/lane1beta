"""Fresh, independently declared typed literal-role source panel. No answer inference."""
import role_source_panel as rp
NAMES=("Liam","Nora","Owen","Sara")
NAME_IDS=(31684,32561,22605,24799)
SEED=2947
TRAIN_PAIRS=((NAMES[0],NAMES[1]),(NAMES[2],NAMES[3]))
HELD_PAIRS=((NAMES[0],NAMES[2]),(NAMES[1],NAMES[3]))
TRAIN=("train-0-0-giver-0","train-0-0-receiver-0","train-0-1-giver-0","train-0-1-receiver-0")
WRAPPER=("train-0-0-giver-1","train-0-0-receiver-1","train-0-1-giver-1","train-0-1-receiver-1")
HELD_KNOWN=("heldout-0-0-giver-2","heldout-0-1-receiver-2","heldout-1-0-giver-2","heldout-1-1-receiver-2")
HELD_UNKNOWN=("heldout-0-0-receiver-2","heldout-0-1-giver-2","heldout-1-0-receiver-2","heldout-1-1-giver-2")
NEGATIVE=("unknown-person","ambiguous-giver","conflicting-giver")
def req(x,m):
 if not x:raise RuntimeError(m)
def panel():
 out=[]
 for split,pairs,templates in (("train",TRAIN_PAIRS,(0,1)),("heldout",HELD_PAIRS,(2,))):
  for i,pair in enumerate(pairs):
   for j in (0,1):
    g,r=pair if j==0 else pair[::-1]
    for role in rp.ROLES:
     for template in templates:
      out.append(rp.source_event(f"{split}-{i}-{j}-{role}-{template}",split,template,g,r,role))
 for key,raw,role,names,status in (
  ("unknown-person",b"Leo gave a note to Liam. Who gave the note?","giver",(("Leo","giver"),("Liam","receiver")),"witnessed"),
  ("ambiguous-giver",b"Liam or Nora gave a note to Owen. Who gave the note?","giver",(("Liam","giver"),("Nora","giver"),("Owen","receiver")),"ambiguous"),
  ("conflicting-giver",b"Liam gave a note to Nora. Actually Owen gave it. Who gave the note?","giver",(("Liam","giver"),("Owen","giver"),("Nora","receiver")),"conflict")):
   out.append(rp.SourceEvent(key,0,raw,"negative",0,role,tuple(rp.span(raw,n,r)for n,r in names),status))
 req(len(out)==27 and len({e.raw for e in out})==27,"distinct source inventory")
 return tuple(out)
def teacher_inventory():
 # Independent supervised train/eval labels. Not called by address or registry.
 truth={}
 for split,pairs,templates in (("train",TRAIN_PAIRS,(0,1)),("heldout",HELD_PAIRS,(2,))):
  for i,pair in enumerate(pairs):
   for j in (0,1):
    for k,role in enumerate(rp.ROLES):
     for t in templates:truth[f"{split}-{i}-{j}-{role}-{t}"]=pair[j^k]
 return truth
