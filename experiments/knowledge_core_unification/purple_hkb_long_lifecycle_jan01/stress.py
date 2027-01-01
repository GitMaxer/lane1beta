"""Fresh preregistered incompatible phase/context patch growth control."""
from .bench import run,B
PLAN=(
 ("stress-half-ctx0",B((0,(0,1)),(1,(0,))),.52),
 ("stress-other-ctx0",B((0,(2,3)),(1,(0,))),-.75),
 ("stress-half-ctx1",B((0,(0,1)),(1,(1,))),1.10),
 ("stress-other-ctx1",B((0,(2,3)),(1,(1,))),-.65),
 ("stress-half-ctx2",B((0,(0,1)),(1,(2,))),.95),
 ("stress-other-ctx2",B((0,(2,3)),(1,(2,))),-1.20),
 ("stress-role-entropy",B((1,(0,)),(5,(1,))),"random"),
 ("global-multi-axis",B(),"global"),
 ("global-original-ABA",B(),"original"),
 ("independent-fit-acquisition",B((1,(0,))),"acquire"),
)
if __name__=="__main__":
    import json
    print(json.dumps(run(276221,PLAN,("strict_local",))),flush=True)
