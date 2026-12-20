"""Crossed scenes for growth with both directions and both voices."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from voice_detail_growth_data import (queries, lessons as earlier, NEW_OBJECTS as PRIOR,
                                       OLD_OBJECTS, EVENTS)

NEW_OBJECTS=("ball","coat","bag","cup")


def lessons():
    # Keep the verified earlier schedule including both perspectives. The only
    # lexical intervention is the item in the statement and the teacher target.
    for prompt,answer in earlier():
        for old,new in zip(PRIOR,NEW_OBJECTS,strict=True):
            if f"the {old} " in answer:
                yield prompt.replace(f"a {old}",f"a {new}"),answer.replace(f"the {old} ",f"the {new} ")
                break
        else:
            raise ValueError("Unidentified lesson")


def evaluation():
    rows=[]
    for i,(sender,receiver,_,when,inverse) in enumerate(EVENTS):
        for item in (NEW_OBJECTS[i],PRIOR[(i+1)%4],OLD_OBJECTS[(i+2)%4]):
            rows.extend(queries(receiver,sender,item,when,inverse))
    yield "forward_0",rows
    yield "reverse_0",rows[::-1]
