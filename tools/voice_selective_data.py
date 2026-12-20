"""Teaching and validation partitions for local interference measurements."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from voice_curriculum import PEOPLE,views
from voice_vocabulary import PEOPLE8

NAMES=PEOPLE8+("Jack","Rose")
ANCHORS=((0,2),(3,5),(1,4),(0,3),(2,5))
LESSONS=((0,8),(1,9),(2,8),(3,9),(4,5),(0,1),(0,6),(1,7))
TRANSFER=((4,8),(5,9),(6,9),(7,8),(0,4),(1,3),(1,5),(2,4))
# No pair of the historical old/novel or new-name test appears in ANCHORS.
# The same previously learned relation is probed with distinct sentences.
def references():
    for style in range(2):
        for flip in range(2):
            for i,(a,b) in enumerate(ANCHORS):
                if flip:
                    a,b=b,a
                pair=views(a,b,("scarf","watch","flag","rope")[2*style+flip],
                           inverse=bool((i+style+flip)%2),variant=bool(style),
                           when=("Yesterday" if (i+flip)%2 else "Today"))
                yield f"anchor_{style}_{flip}_{i}",(PEOPLE[a],PEOPLE[b]),pair


def relation(a,b,noun,loan,inverse,when,*,people=NAMES):
    if not loan:
        return views(a,b,noun,people=people,inverse=inverse,when=when)
    left,right=people[a],people[b]
    scene=(f"{when} {right} borrowed a {noun} from {left}." if inverse
           else f"{when} {left} lent {right} a {noun}.")
    return [(scene+f" Who lent the {noun}?",f"{left} lent it to {right}."),
            (scene+f" Who borrowed the {noun}?",f"{right} borrowed it from {left}.")]


def lexical_lessons():
    # Matched scenes. Names, nouns, direction and order do not predict the verb.
    for reverse in range(2):
        for i,(a,b) in enumerate(LESSONS):
            if reverse:
                a,b=b,a
            for mode in range(2):
                loan=(i+mode+reverse)%2
                pair=relation(a,b,("brush","drum")[reverse],loan,bool((i+reverse)%2),
                              ("Today","Yesterday")[reverse])
                yield f"extend_{i}_{reverse}_{loan}",(NAMES[a],NAMES[b]),pair


def mixed():
    # Two exposures to the same 32 questions, opposite positions within
    # each 16-prompt physiological sequence. Pairs never appear in teaching.
    for block in (0,1):
        rows=[]
        for i in (0,4,1,5):
            j=i+2*block
            a,b=TRANSFER[j]
            if j%2:
                a,b=b,a
            for turn in (0,1):
                loan=(turn+block+j//4+j%2)%2
                pair=relation(a,b,("vase","bat","cap","fan","jar","bell","doll","kite")[j],
                              loan,bool((block+j%2)%2),("Yesterday","Today")[j//4])
                rows.extend(pair[::-1] if (j+turn)%2 else pair)
        yield f"forward_{block}",rows
        yield f"reverse_{block}",list(reversed(rows))


def independent():
    """Unseen pair and object combinations, fixed before running this check."""
    events=[]
    scenes=((0,9,"saucer"),(8,3,"coin"),(4,7,"packet"),(6,5,"comb"))
    for i,(a,b,thing) in enumerate(scenes):
        for j in (0,1):
            batch=relation(a,b,thing,loan=bool(j^(i%2)),inverse=bool(i%2),
                           when=("Yesterday","Today")[i//2])
            events.extend(batch if (i+j)%2==0 else batch[::-1])
    yield "forward_hold",events
    yield "reverse_hold",list(reversed(events))
