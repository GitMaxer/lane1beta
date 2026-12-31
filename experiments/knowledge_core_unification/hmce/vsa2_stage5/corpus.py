"""Authored matched role frames; fit/cal/evaluation names and predicate sets disjoint.
Mentions and lexical predicate span are externally declared, not discovered.
Label 2 means no independently asserted one-way role (not a factual judgment).
"""
from dataclasses import dataclass
import re
FIT=(
("A V B.",0),("A deliberately V B.",0),("A had P B.",0),("Earlier, A V B.",0),
("A V B yesterday.",0),("A directly V B.",0),
("A was P by B.",1),("A had been P by B.",1),("A was directly P by B.",1),
("Earlier, A was P by B.",1),("A was P yesterday by B.",1),("A was deliberately P by B.",1),
("A did not X B.",2),("A may X B.",2),("Did A X B?",2),("If A V B, wait.",2),
("A was not P by B.",2),("A might be P by B.",2),("Was A P by B?",2),
("If A was P by B, wait.",2),("A and B V each other.",2),("A never V B.",2),
("Perhaps A V B.",2),("Perhaps A was P by B.",2))
CAL_EXTRA=(
("A immediately V B.",0),("A was immediately P by B.",1),
("A could X B.",2),("A could be P by B.",2),
("Did A really X B?",2),("Was A really P by B?",2))
HELD_EXTRA=(
("Without delay, A V B.",0),("A subsequently V B.",0),("Only then did A X B.",0),
("Yesterday A had finally P B.",0),("A ended up being P by B.",1),
("A has been P by B.",1),("A was eventually P by B.",1),("A got P by B.",1),
("No one knows whether A V B.",2),("No one knows whether A was P by B.",2),
("Would A X B?",2),("Would A be P by B?",2),
("A was supposedly P by B.",2),("A almost V B.",2),("Unless A V B, stop.",2),
("A and B both V.",2))
# semantic negative with the exact same grammar as positive templates:
# no independently observed directional action, a lexical or world-scope gate is needed.
VERBS={
"fit":(("praised","praised","praise"),("helped","helped","help"),("guided","guided","guide"),("followed","followed","follow"),("called","called","call"),("thanked","thanked","thank")),
"cal":(("welcomed","welcomed","welcome"),("visited","visited","visit"),("trained","trained","train"),("advised","advised","advise")),
"held":(("rescued","rescued","rescue"),("introduced","introduced","introduce"),("protected","protected","protect"),("encouraged","encouraged","encourage"),("photographed","photographed","photograph"),("interviewed","interviewed","interview")),
"semantic":(("resembled","resembled","resemble"),("matched","matched","match"),("mirrored","mirrored","mirror"),("equaled","equaled","equal"))}
NAMES={
"fit":(("Lena","Omar"),("Milo","Zoe"),("Ira","Nils"),("Ruth","Eli"),("Dara","Paul"),("Hana","Joel")),
"cal":(("Marta","Finn"),("Nora","Jules"),("Rene","Tess"),("Vera","Hugo")),
"held":(("Amelia","Marcus"),("Kieran","Sofia"),("Leona","Felix"),("Dorian","Aisha"),("Miriam","Jonas"),("Isabel","Theo")),
"semantic":(("Yara","Colin"),("Anika","David"),("Alina","Soren"),("Malik","Helen"))}
@dataclass(frozen=True)
class Row:
    group:str
    split:str
    family:str
    text:str
    mentions:tuple
    predicate:tuple
    actor:int
def expand(template,names,verbs):
    m={'A':names[0],'B':names[1],'V':verbs[0],'P':verbs[1],'X':verbs[2]}
    s='';spans={};end=0
    for v in re.finditer(r'\b[ABVPX]\b',template):
        s+=template[end:v.start()];start=len(s);key=v[0];s+=m[key]
        spans[key]=(start,len(s));end=v.end()
    s+=template[end:]
    return s,(spans['A'],spans['B']),next(spans[k] for k in ('V','P','X') if k in spans)
def rows():
    out=[]
    for split,templates,domain in (('fit',FIT,'fit'),('cal_known',FIT,'cal'),
                                   ('cal_new',CAL_EXTRA,'cal'),('held_known',FIT,'held'),
                                   ('held_new',HELD_EXTRA,'held'),
                                   ('held_semantic',(("A V B.",2),("A V B yesterday.",2)),'semantic')):
        for j,(template,y) in enumerate(templates):
            for i,verb in enumerate(VERBS[domain]):
                names=NAMES[domain][(i+j)%len(NAMES[domain])]
                # pairwise swaps, preserving actor-position label but changing identity
                for swap in (0,1):
                    text,m,p=expand(template,names[::(-1 if swap else 1)],verb)
                    out.append(Row(f"{split}:{j}:{i}",split,template,text,m,p,y))
    assert len({r.text for r in out})==len(out)
    return tuple(out)
