"""An unseen distance to the complementary role. No new read-gate training."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from voice_partner_vocab import NAMES

# The last step of these productive clauses is one event later for the sender.
STUDY=((0,10),(1,10),(2,10),(3,10),(4,11),(5,11),(6,11),(7,11))
TRANSFER=((4,10),(5,10),(6,10),(7,10),(0,11),(1,11),(2,11),(3,11))


def scene(a,b,thing,when,inverse):
    if inverse:
        return f"{when} {b} was sent a {thing} by {a}."
    return f"{when} {a} sent {b} a {thing}."


def views(a,b,thing,when,inverse):
    stem=scene(a,b,thing,when,inverse)
    return [(stem+f" Who sent the {thing}?",f"{a} sent it over to {b}."),
            (stem+f" Who received the {thing}?",f"{b} got it from {a}.")]


def lessons():
    for i,(l,r) in enumerate(STUDY):
        for j,(a,b) in enumerate(((l,r),(r,l))):
            a,b=NAMES[a],NAMES[b]
            yield (f"send_{i}_{j}",(a,b),
                   views(a,b,("book","hat")[(i+j)%2],("Today","Yesterday")[i%2],bool(i//2%2)))


def phase_for(encode,phase):
    from ziwago.cognition.language.role_alignment import (
        fit_span_alignment,fit_span_widths,transport_event)
    from ziwago.cognition.language.query_preparation import validate_phase_map
    maps=list(phase["span_maps"])
    widths=list(phase["span_widths"])
    for when in ("Today","Yesterday"):
        rows=[(encode(scene(NAMES[a],NAMES[b],obj,when,False)),
               encode(scene(NAMES[a],NAMES[b],obj,when,True)))
              for (a,b),obj in zip(STUDY,("book","hat","map","pen")*2,strict=True)]
        mapping=fit_span_alignment(rows)
        maps.append(mapping)
        widths.extend(fit_span_widths([a for a,b in rows],[mapping]))
        if any(transport_event(b,maps)!=a or transport_event(a,maps)!=a for a,b in rows):
            raise ValueError("Ambiguous send calibration")
    return validate_phase_map(dict(phase,span_maps=maps,span_widths=widths))


def evaluation():
    batch=[]
    for i,(l,r) in enumerate(TRANSFER):
        a,b=(l,r) if i%2==0 else (r,l)
        items=views(NAMES[a],NAMES[b],("ring","plate","box","card","bell","pin","brush","key")[i],
                    ("Today","Yesterday")[i//4],bool(i//2%2))
        batch.extend(items[::-1] if i%2 else items)
    yield "forward_0",batch
    yield "reverse_0",list(reversed(batch))
