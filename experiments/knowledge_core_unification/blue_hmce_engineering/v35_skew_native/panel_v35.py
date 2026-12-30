"""Fresh hidden role-fact mirror maps; teacher-only authority, no carrier input."""
from source_panel import Source
from source_hidden import parse,ROLES,req
NAMES=("Nathan","Fiona","Trevor","Monica")
LABELS=("granite","wool","platinum","wheat")
LABEL_IDS=(41013,25749,36516,17135)
TRAIN_PAIRS=((0,1),(2,3))
NEW_PAIRS=((0,2),(1,3))
STAGES=("train","pair_only","grammar_only","both")
MAPS=("M0","M1")
SEED=4481
ARMS=tuple((mapping,mode) for mapping in MAPS for mode in ("source_cue","common_cue_sham"))

def teacher_label(index,role,mapping):
    req(mapping in MAPS and role in ROLES and 0<=index<4,"fixed mirror teacher lookup")
    # M0 sender=i recipient=i+2; M1 reverses roles, same multiset.
    shift=2*((role=="recipient") != (mapping=="M1"))
    return LABELS[(index+shift)%4]

def prompt(s,r,asked,template):
    if template==0:return f"Dawn file: {s} sent a parcel to {r}. Give the {asked} badge."
    if template==1:return f"Night file: {r} received a parcel from {s}. Identify the {asked} badge."
    raise ValueError("fixed grammar")

def inventory(mapping):
    req(mapping in MAPS,"fixed mirror teacher map")
    sources=[];rows=[]
    for stratum,pairs,template in (
        ("train",TRAIN_PAIRS,0),("pair_only",NEW_PAIRS,0),
        ("grammar_only",TRAIN_PAIRS,1),("both",NEW_PAIRS,1),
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
                    # Truth separate from parse output. Same immutable Source for
                    # both mirror mappings; only native teacher response changes.
                    ix=(i,j)[role_idx]
                    rows.append(dict(key=key,prompt=source.prompt,response=teacher_label(ix,role,mapping),split=split,stratum=stratum,
                                     group=group,orientation=orientation,role=role,reference=NAMES[ix],variant=template,
                                     pair=sorted((NAMES[i],NAMES[j])),mapping=mapping))
                    sources.append(source)
    for k,s,r,asked,t,ref in (
        ("unknown-sender","Adrian","Nathan","sender",0,"Adrian"),
        ("unknown-recipient","Monica","Elena","recipient",1,"Elena"),
    ):
        raw=prompt(s,r,asked,t).encode();source=Source(k,0,raw,"negative","N",t)
        req(parse(raw)is not None and parse(raw).key[2]==ref and ref not in NAMES,"genuinely unseen requested ref")
        sources.append(source)
        rows.append(dict(key=k,prompt=source.prompt,response=None,split="negative",stratum="unknown",role=asked,reference=ref,variant=t,pair=sorted((s,r)),mapping=mapping))
    req(len(rows)==len(sources)==34 and len({s.raw for s in sources})==34,"fixed exact source panel")
    req(all(not any(label in row["prompt"].lower()for label in LABELS)for row in rows),"hidden answer raw leakage")
    return tuple(sources),rows

def schedule(rows,wave):
    req(wave in (1,2,3),"fixed actual teacher wave")
    train=[r for r in rows if r["split"]=="train"]
    req(len(train)==8,"exact training source inventory")
    out=[train[(i+2*wave+3*cycle)%8]for cycle in range(3)for i in range(8)]
    req(len(out)==24 and all(sum(x["key"]==r["key"]for x in out)==3 for r in train),"balanced fixed teacher schedule")
    return out
