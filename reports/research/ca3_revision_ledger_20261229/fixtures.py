FAMILIES=(("follows","followed"),("visits","visited"),("guides","guided"))
TRAIN=(("carpenter","teacher"),("singer","lawyer"),("baker","farmer"))
HOLDOUT=(("doctor","pilot"),("young architect","old engineer"),("marine biologist","station manager"),("astronomer","violinist"))
def active(a,v,b):return f"The {a} {v} the {b}."
def passive(a,p,b):return f"The {b} is {p} by the {a}."
