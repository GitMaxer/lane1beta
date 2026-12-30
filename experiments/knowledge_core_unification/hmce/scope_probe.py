"""Follow-up to V1 negation failure. No hardcoded scope cue in the learner.
Fit/cal vocabulary and topic is disjoint from held topic; authored lexical
scope patterns remain shared. Not a general negation or discourse parser.
"""
import json
from experiment import build,NEGATED,UNSEEN_PARAPHRASES,PANEL
from classifier import Atlas
from scope import Scope,ScopeObservation

FIT_ASSERTED=[
 "the bell is audible","the road is clear","a glass contains water",
 "a crane lifts a beam","a train departs soon","a room has windows",
 "the battery holds charge","the milk is cold",
]
FIT_WITHHOLD=[
 "the bell is not audible","the road is not clear",
 "there is no glass on the table","there is no crane on site",
 "if the train departs soon","if the room has windows",
 "whether the battery holds charge","whether the milk is cold",
]
CAL_ASSERTED=[
 "the lamp is bright","a cloud hangs above us","the rope supports a basket",
 "a ring lies in a box","a board rests on a bench","a watch displays hours",
 "the closet contains coats","the garden contains herbs",
]
CAL_WITHHOLD=[
 "the lamp is not bright","the cloud is not above us",
 "there is no rope under us","there is no ring in the box",
 "if the board rests on a bench","if a watch displays hours",
 "whether the closet contains coats","whether the garden contains herbs",
]
# New held families beyond the original eight negated category sentences.
HELD_WITHHOLD=[
 "if a hub links several clusters","whether a hypothesis requires testing",
 "there is no sensor directly measuring sound","this forecast is not of the future",
 "a legend is never a literal expression","the patient barely receives anything",
 "perhaps a normative rule states an obligation",
 "the alleged procedure explains how to calibrate",
]
HELD_ASSERTED=[
 "the hub links distant groups","the hypothesis requires further testing",
 "a sensor measured the current","a forecast predicts future demand",
 "not only a forecast but also an empirical model",
 "a normative rule prohibits no particular action here",
 "the patient, not the agent, receives the gift",
 "the literal text contains the word 'if'",
]

def build_scope():
    return Scope(ScopeObservation(f"{split}-{a}-{i}",f"{split}-{a}-{i}",split,r.encode(),a)
        for split,a,rs in (("fit",True,FIT_ASSERTED),("fit",False,FIT_WITHHOLD),
                           ("cal",True,CAL_ASSERTED),("cal",False,CAL_WITHHOLD))
        for i,r in enumerate(rs))

def run():
    scope=build_scope();atlas=Atlas(build(7411,guarded=True))
    neg=[]
    for label,raw in NEGATED:
        q=scope.apply(atlas,raw.encode())
        a=next(c for c in q["source_profile"].units[0].cells if c.label==label)
        b=next(c for c in q["scoped_profile"].units[0].cells if c.label==label)
        neg.append(dict(raw=raw,label=label,before=a.status,after=b.status,veto=bool(q["vetoes"][0])))
    rows=[]
    for asserted,rs in ((True,HELD_ASSERTED),(False,HELD_WITHHOLD)):
        for raw in rs:
            q=scope.apply(atlas,raw.encode())
            rows.append(dict(raw=raw,asserted=asserted,veto=bool(q["vetoes"][0]),
                            cues=[x[0] for x in q["vetoes"][0]],
                            admitted_before=sum(bool(c.sign) for c in q["source_profile"].units[0].cells),
                            admitted_after=sum(bool(c.sign) for c in q["scoped_profile"].units[0].cells)))
    return dict(scope_pin=scope.pin,patterns=scope.patterns,fit=16,cal=16,
        original_negation=neg,held_scope=rows,
        false_positive_before=sum(x["before"]=="candidate_positive" for x in neg),
        false_positive_after=sum(x["after"]=="candidate_positive" for x in neg),
        held_veto_nonasserted=sum(x["veto"] for x in rows if not x["asserted"]),
        held_false_veto_asserted=sum(x["veto"] for x in rows if x["asserted"]))
if __name__=="__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
