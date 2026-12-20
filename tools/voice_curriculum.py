"""Synthetic, explicitly supervised transfer events for the compact speech lab.

Study material is separate from tests. The active policy sees only the
participant pairs of available lessons. It never writes its own predictions
back into a lesson.
"""
from itertools import combinations

PEOPLE = ("Alice", "Bob", "Carol", "David", "John", "Mary")
RING = tuple((i,(i+1)%6) for i in range(6))
OFFERS = {
    "batch_a": ((0,1),(2,3),(4,5)),
    "batch_b": ((0,3),(1,4),(2,5)),
    "batch_c": ((0,2),(3,5),(1,4)),
}


def views(a,b,noun,*,when="Today",inverse=False,variant=False,people=PEOPLE):
    giver,receiver=people[a],people[b]
    scene=(f"{when} {receiver} received a {noun} from {giver}." if inverse
           else f"{when} {giver} gave {receiver} a {noun}.")
    verbs=("handed over","got") if variant else ("gave","received")
    return [(scene+f" Who {verbs[0]} the {noun}?",f"{giver} gave it to {receiver}."),
            (scene+f" Who {verbs[1]} the {noun}?",f"{receiver} got it from {giver}.")]


def material(key):
    edges=RING if key=="seed" else OFFERS[key]
    noun="book" if key=="seed" else "map"
    for reverse in (False,True):
        for i,(a,b) in enumerate(edges):
            if reverse:
                a,b=b,a
            yield f"{key}_{i}_{int(reverse)}",(PEOPLE[a],PEOPLE[b]),views(a,b,noun)


def held_pairs():
    taught={tuple(sorted(edge)) for group in [RING,*OFFERS.values()] for edge in group}
    held=sorted(set(combinations(range(6),2))-taught)
    if len(held)!=4:
        raise ValueError("Unexpected overlap")
    return held


def challenge():
    """Same held-out relations, changed question verbs and different objects."""
    for reverse in (False,True):
        group=[]
        for i,(a,b) in enumerate(held_pairs()):
            if reverse:
                a,b=b,a
            pair=views(a,b,("stamp","ball","coin","ring")[i],when="Today" if reverse else "Yesterday",
                       inverse=(i%2==0)^reverse,variant=True)
            group.extend(pair[::-1] if (i%2==1)^reverse else pair)
        yield "challenge_"+str(int(reverse)),group


def evaluation():
    held=held_pairs()
    for reverse in (False,True):
        group=[]
        for i,(a,b) in enumerate(held):
            if reverse:
                a,b=b,a
            pair=views(a,b,("key","ticket","gift","card")[i],when="Yesterday" if reverse else "Today",
                       inverse=(i%2==1)^reverse)
            group.extend(pair[::-1] if (i%2==0)^reverse else pair)
        yield "novel_"+str(int(reverse)),group
    group=[]
    for i,(a,b) in enumerate(RING):
        pair=views(a,b,"cup",when="Yesterday",inverse=i%2==1)
        group.extend(pair[::-1] if i%2 else pair)
    yield "old",group
