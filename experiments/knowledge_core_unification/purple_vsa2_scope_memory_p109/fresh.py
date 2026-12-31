"""Fresh marker families, increased load; no tuning on this panel."""
import argparse,json
from collections import Counter
import math
from .scope_memory import Theta,Memory,Witness,ScopePages
from .run import tok
from ..purple_vsa2_scope_role_p108.bpe import BPE

MARKERS=(("during sleep","imagined"),("in a fairy tale","fiction"),
         ("according to hearsay","reported"),("in a virtual exercise","simulated"),
         ("as a conjecture","hypothetical"),("in a game","simulated"),
         ("in a fantasy","imagined"),("in a story","fiction"),
         ("according to a witness statement","reported"),("in a model","simulated"),
         ("as a possibility","hypothetical"),("in an exercise","simulated"))
FIT=("Karel greeted Dana","Miro followed Vera","Rina reached Oleg","Noel helped Ada",
     "Enzo contacted Lea","Hugo welcomed Nina","Timo phoned Hana","Omar invited Lisa",
     "Eli thanked Mira","Gina noticed Ken","Ravi approached Inga","Luca congratulated Anne",
     "Bela saw Rosa","Maja visited Finn","Clio assisted Jaro","Erik encouraged Iris",
     "Lena met Axel","Nina embraced Otto","Vik observed Sara","Nora welcomed Aron",
     "Remy called Lila","Sven brought Pia","Joan praised Ed","Tess sought Rolf")
HELD=("Camille found Anya","Emil supported Daria","Viktor guided Noa","Pavel recognized Maia")
UNKNOWN=("Camille found Anya during the day","Emil supported Daria","Viktor read a fairy tale by himself",
         "Pavel recognized Maia in a model yesterday","Viktor discussed a possibility with Noa")

def run(path):
    codec=BPE(path);out=[]
    for seed in (9923,9931,9941):
        for d in (64,256,512):
            t=Theta(d,seed,tuple(sorted({label for _,label in MARKERS})))
            old=Memory(t);pairs=[]
            for j,(marker,label) in enumerate(MARKERS):
                rows=tuple(Witness(f"fresh-{j}-{k}",f"group-{j}-{k}",tok(codec,FIT[2*j+k]),
                                     tok(codec,FIT[2*j+k],marker),label) for k in (0,1))
                pairs.append(rows)
            for pair in pairs[:6]:
                for w in pair:old=old.acquire(w)
            new=old
            for pair in pairs[6:]:
                for w in pair:new=new.acquire(w)
            oldpages=ScopePages.build(old)
            pages=ScopePages.build(new,oldpages)
            assert all(set(previous)<=set(current) for previous,current in zip(oldpages.pages,pages.pages))
            def classify(m,indices,joint,partition=None):
                r=Counter()
                for j in indices:
                    marker,label=MARKERS[j]
                    for text in HELD:
                        x=m.read(tok(codec,text,marker),joint=joint,partition=partition)
                        r[("correct" if x.candidate==label else "wrong") if x.status=="scope_candidate" else x.status]+=1
                        assert not x.fact_authority
                return dict(r)
            c1=old.joint_coefficients()[1];c2=new.joint_coefficients()[1]
            out.append(dict(seed=seed,width=d,direct_old=classify(old,range(6),False),
                direct_retained=classify(new,range(6),False),direct_new=classify(new,range(6,12),False),
                joint_old=classify(old,range(6),True),joint_retained=classify(new,range(6),True),
                joint_new=classify(new,range(6,12),True),
                paged_retained=classify(new,range(6),True,pages),paged_new=classify(new,range(6,12),True,pages),
                pages_before=len(oldpages.pages),pages_after=len(pages.pages),
                paged_numeric_payload=pages.numeric_payload(new),old_layout_retained=True,
                joint_condition_before=c1 if math.isfinite(c1) else None,
                joint_condition_after=c2 if math.isfinite(c2) else None,
                unknown=dict(Counter(new.read(tok(codec,x),joint=True).status for x in UNKNOWN)),
                fixed_theta=t.digest==new.theta.digest,changed_M=new.digest!=old.digest))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("assets");a=p.parse_args()
    print(json.dumps(run(a.assets),indent=2,sort_keys=True,allow_nan=False))
