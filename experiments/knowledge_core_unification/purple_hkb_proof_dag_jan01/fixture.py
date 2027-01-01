from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.bound_world import paired,draws
from paths import Step,Chain

HOME=("lab","north",7)
SOUTH=("lab","south",7)
ROLES=("agent","patient")
def fixture(seed,n=24,hubs=4):
    root=[f"root-{i}" for i in range(n)]
    mid=[f"mid-{i}" for i in range(hubs)]
    last=[f"last-{i}" for i in range(hubs)]
    end=[f"end-{i}" for i in range(hubs)]
    other=["fork","fork2","bad","weak","gone","contradiction","new"]
    ids=root+mid+last+end+other
    b=KnowledgeBody("proof-dag",ids,dict.fromkeys(("a","b","c"),ROLES))
    states=draws(seed,len(ids));state=dict(zip(ids,states.values()))
    evidence={}
    def write(event,left,op,right,place=HOME,groups=("red","blue"),revision=0,present=True):
        from experiments.knowledge_core_unification.hkb.contract import decode,encode
        receipts=[]
        for g in groups:
            packet=paired(event,g,"fit",left,op,right,state[left],state[right],place=place,revision=revision)
            if not present:
                obj=decode(packet);obj["present"]=False
                for key in ("before","after","before_levels","after_levels","intervals"): obj[key]={}
                packet=encode(obj)
            receipt=b.write(packet,expected_prior=revision-1 if revision else None).receipt
            receipts.append(receipt)
        evidence[event]=receipts
        return receipts
    for i,r in enumerate(root):write("a-"+r,r,"a",mid[i%hubs])
    for i in range(hubs):
        write("b-"+mid[i],mid[i],"b",last[(i+seed)%hubs])
        write("c-"+last[i],last[i],"c",end[(i+seed)%hubs])
        # independent south path available; mixing episodes remains prohibited.
        write("south-b-"+mid[i],mid[i],"b",last[(i+seed+1)%hubs],place=SOUTH)
    write("fork-1","fork","a",mid[0]);write("fork-2","fork","a",mid[1])
    write("fork2-1","fork2","a",mid[0]);write("fork2-2","fork2","a","gone")
    write("weak","weak","a",mid[0],groups=("red",))
    write("negative","bad","a",mid[0],present=False)
    write("conflict","contradiction","a",mid[0],groups=("red",))
    write("conflict","contradiction","a",mid[1],groups=("blue",))
    steps=tuple(Step(HOME,p,*ROLES) for p in ("a","b","c"))
    paths=tuple(Chain(r,steps) for r in root)
    expected={r:end[(i+2*seed)%hubs] for i,r in enumerate(root)}
    return b,write,evidence,steps,paths,expected

