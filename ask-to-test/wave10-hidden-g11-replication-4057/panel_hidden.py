"""Prospective independent source groups and separate teacher-only hidden map.
Not imported by source_hidden.py and not passed to geometry/source hooks.
"""
from source_panel import Source
from source_hidden import parse,ROLES,req
NAMES=("Alice","James","Sophie","Daniel")
BADGES=("marble","brass","quartz","nickel")
BADGE_IDS=(30623,20422,47969,30666)
TRAIN_PAIRS=((0,1),(2,3))
NEW_PAIRS=((0,2),(1,3))
STAGES=("train","pair_only","grammar_only","both")
SEED=4057

def prompt(s,r,asked,template):
    if template==0:return f"Dawn file: {s} sent a parcel to {r}. Give the {asked} badge."
    if template==1:return f"Night file: {r} received a parcel from {s}. Identify the {asked} badge."
    raise ValueError("fixed grammar")

def inventory():
    sources=[];truth={};rows=[]
    for stratum,pairs,template in (
        ("train",TRAIN_PAIRS,0),
        ("pair_only",NEW_PAIRS,0),
        ("grammar_only",TRAIN_PAIRS,1),
        ("both",NEW_PAIRS,1),
    ):
        for group,pair in enumerate(pairs):
            for orientation in (0,1):
                i,j=pair if orientation==0 else pair[::-1]
                for role_idx,role in enumerate(ROLES):
                    raw=prompt(NAMES[i],NAMES[j],role,template).encode()
                    key=f"{stratum}-{group}-{orientation}-{role}"
                    split="train"if stratum=="train"else"heldout"
                    source=Source(key,0,raw,split,"B",template)
                    f=parse(raw);req(f is not None and f.key[2]==NAMES[(i,j)[role_idx]],"exact supplied grammar")
                    # Truth mapping computed independently from enumerated ordered
                    # participant roles, never from parser output.
                    response=BADGES[(i,j)[role_idx]]
                    truth[key]=response
                    rows.append(dict(key=key,prompt=source.prompt,response=response,split=split,stratum=stratum,
                                     group=group,orientation=orientation,role=role,variant=template,
                                     pair=sorted((NAMES[i],NAMES[j]))))
                    sources.append(source)
    for k,s,r,asked,t in (
        ("unknown-sender","Helen","Alice","sender",0),
        ("unknown-recipient","Daniel","Hugo","recipient",1),
    ):
        raw=prompt(s,r,asked,t).encode();source=Source(k,0,raw,"negative","N",t)
        req(parse(raw)is not None and parse(raw).key[2]not in NAMES,"genuinely unseen requested ref")
        sources.append(source)
        rows.append(dict(key=k,prompt=source.prompt,response=None,split="negative",stratum="unknown",role=asked,variant=t,pair=sorted((s,r))))
    req(len(rows)==len(sources)==34 and len(truth)==32 and len({s.raw for s in sources})==34,"fixed exact source panel")
    req(all(not any(label in row["prompt"].lower()for label in BADGES)for row in rows),"hidden answer raw leakage")
    return tuple(sources),rows,truth

def schedule(rows,wave):
    # 3 cycles of 8 train rows per wave; equal 72 native lessons per arm,
    # deterministic rotated order. No held/unknown teacher exposures.
    req(wave in (1,2,3),"fixed actual teacher wave")
    train=[r for r in rows if r["split"]=="train"]
    req(len(train)==8,"exact training source inventory")
    out=[train[(i+2*wave+3*cycle)%8]for cycle in range(3)for i in range(8)]
    req(len(out)==24 and all(sum(x["key"]==r["key"]for x in out)==3 for r in train),"balanced fixed teacher schedule")
    return out
