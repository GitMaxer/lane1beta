"""Independent authored marked/ordinary source pairs, no answer IDs."""
import argparse,json
from collections import Counter
import numpy as np
from ..purple_vsa2_scope_role_p108.bpe import BPE
from .scope_memory import Theta,Memory,Witness,insertion

# Candidate code labels fixed, source phrases only enter via witnessed pairs.
MARKERS=(("in a dream","imagined"),("in a novel","fiction"),
         ("according to a rumor","reported"),("in a simulation","simulated"),
         ("as a hypothesis","hypothetical"),("in a rehearsal","simulated"))
FIT=(("Lena phoned Omar","Nora greeted Sam"),
     ("Ada helped Ivan","Hana welcomed Eli"),
     ("Ira noticed Max","Zoe contacted Finn"),
     ("Aria followed Bo","Leo invited Mia"),
     ("Vera met Kai","Rui observed Nia"),
     ("Tara reached Lou","Nell approached Dan"))
HELD=("Pavel admired Esme","Sasha delivered a message to Hana","Mina encouraged Ivo",
      "Dara found Jules","Ren invited Suri","Ari praised Niko","Tess visited Owen","Noa greeted Erik")
UNKNOWN=("Pavel admired Esme","Ari discussed dreams with Noa","Mina read a novel yesterday",
         "Dara worked on a simulation","Ren called Ivo as usual","Ari told Niko about a rumor",
         "Tess spoke to Owen in a rehearsal yesterday","Noa greeted Erik in a story",
         "Dara mentioned a hypothesis before lunch","Mina wrote about fiction today")

def tok(codec,base,marker=""):
    return codec.encode(" "+base+(" "+marker if marker else "")+".")

def main():
    a=argparse.ArgumentParser();a.add_argument("assets");p=a.parse_args()
    codec=BPE(p.assets)
    report=[]
    for seed in (9893,9901,9917):
        for width in (64,256,512):
            theta=Theta(width,seed,tuple(sorted({label for _,label in MARKERS})))
            old=Memory(theta)
            witnesses=[]
            for j,((phrase,label),bases) in enumerate(zip(MARKERS,FIT,strict=True)):
                rows=[Witness(f"src-{j}-{k}",f"group-{j}-{k}",tok(codec,text),tok(codec,text,phrase),label)
                      for k,text in enumerate(bases)]
                assert all(insertion(w.plain,w.marked) for w in rows)
                witnesses.append(rows)
            for pair in witnesses[:2]:
                for w in pair:old=old.acquire(w)
            before=old;new=old
            for pair in witnesses[2:]:
                for w in pair:new=new.acquire(w)
            def classify(m,indices,joint=False):
                out=Counter()
                for j in indices:
                    phrase,label=MARKERS[j]
                    for text in HELD:
                        x=m.read(tok(codec,text,phrase),joint=joint)
                        if x.status=="scope_candidate":out["correct" if x.candidate==label else "wrong"]+=1
                        else:out[x.status]+=1
                        assert not x.fact_authority and not x.execution_permitted
                return dict(out)
            unknown=Counter(new.read(tok(codec,x)).status for x in UNKNOWN)
            assert not unknown["scope_candidate"]
            # Revocation and scope disagreement on the same syntactic marker.
            victim=witnesses[2][0]
            cut=new.revoke(victim.source,victim.revision)
            conflict=Witness("contradictory","independent-third",tok(codec,"Nell heard Mae"),
                tok(codec,"Nell heard Mae",MARKERS[2][0]),"imagined")
            disputed=new.acquire(conflict)
            text=tok(codec,HELD[0],MARKERS[2][0])
            assert cut.read(text).status=="insufficient"
            assert disputed.read(text).status=="conflict"
            report.append(dict(seed=seed,width=width,
                missing_before=classify(before,range(2,6)),known_after=classify(new,range(2,6)),
                protected_before=classify(before,range(2)),protected_after=classify(new,range(2)),
                joint_new=classify(new,range(2,6),True),joint_protected=classify(new,range(2),True),
                joint_condition=new.joint_coefficients()[1],
                joint_unknown=dict(Counter(new.read(tok(codec,x),joint=True).status for x in UNKNOWN)),
                frozen_repeat=before.digest==old.digest,theta_unchanged=new.theta.digest==before.theta.digest,
                M_changed=new.digest!=before.digest,unknown=dict(unknown),
                revoked=cut.read(text).status,disputed=disputed.read(text).status,
                numeric_payload_bytes=len(new.signal().astype("<f8").tobytes())))
    print(json.dumps(report,indent=2,sort_keys=True))

if __name__=="__main__":main()
