# Three syntactic families, explicit paired sensory calibration. No target IDs.
FAMILIES = (
    ("follows", "followed", "ignores"),
    ("visits", "visited", "avoids"),
    ("guides", "guided", "blocks"),
)
TRAIN = (
    ("carpenter", "teacher"),
    ("singer", "lawyer"),
    ("baker", "farmer"),
)
HELDOUT = (
    ("doctor","pilot","guard"),
    ("mechanic","dancer","clerk"),
    ("young architect","old engineer","writer"),
    ("marine biologist","station manager","surveyor"),
    ("astronomer","violinist","chemist"),
)
def active(a,v,b):return f"The {a} {v} the {b}."
def passive(a,p,b):return f"The {b} is {p} by the {a}."
def train_pairs(v,p):return [(active(a,v,b),passive(a,p,b)) for a,b in TRAIN]
def cases(v,p,other,a,b,c):
    base=active(a,v,b)
    return (
      ("exact",base,base,True),
      ("equivalent",base,passive(a,p,b),True),
      ("unseen_equivalent",base,f"It is the {b} that the {a} {v}.",True),
      ("role_swap_active",base,active(b,v,a),False),
      ("role_swap_passive",base,passive(b,p,a),False),
      ("negation",base,f"The {b} is not {p} by the {a}.",False),
      ("replacement",base,passive(a,p,c),False),
      ("unknown_predicate",base,active(a,other,b),False),
      ("tail_contrast",base,passive(a,p,b)+" This is false.",False),
    )
