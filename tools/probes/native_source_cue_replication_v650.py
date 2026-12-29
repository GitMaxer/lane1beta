#!/usr/bin/env python3
"""Independent source/seed replication of joint B source scope + U evidence."""
from __future__ import annotations
import argparse,json,sys
from datetime import date
from pathlib import Path
from functools import partial
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_open_role_continual_v613 import run
from tools.probes.native_language_source_v591 import NEW,STABLE
from tools.probes.deep_research.native_language_source_observation import SourceFact
from tools.probes.native_role_context_audit_v632 import DEV_FORMS
from tools.probes.native_scope_role_crossover_v639 import PAIRS
from tools.probes.native_coupled_margin_v630 import protocol
from tools.probes.native_split_local_v619 import REFUSAL

B={27:"Co",28:"Ni",34:"Se",36:"Kr",37:"Rb",38:"Sr"}
SOURCE="https://list.iupac.org/reports/periodic_table/IUPAC_Periodic_Table-1May13.pdf"
PUB="2013-05-01"
UT=(39,40,41,42,43,44)
UH=(45,46,48,49,50,51)
UF=(54,55,56,57,58,59)
A=(113,114,115,116,117,118)
def inventory():
    inventories=[set(A),set(B),set(UT),set(UH),set(UF)]
    if any(x&y for i,x in enumerate(inventories) for y in inventories[i+1:]):
        raise ValueError("source and held unknown identities overlap")
    facts=tuple(SourceFact((str(n),"chemical-symbol","IUPAC"),"IUPAC",SOURCE,PUB,
           date.fromisoformat(PUB).toordinal(),f"What is the chemical symbol for element {n}?"," "+sym) for n,sym in B.items())
    held=[GenerationCase(f"newB-{n}-{i}",f"newB-{i}",f.format(n=n),(sym,))
       for n,sym in B.items() for i,f in enumerate(DEV_FORMS)]
    for group,fs in (("scopeA",dict(sorted({**NEW,**STABLE}.items()))),("scopeB",B)):
        ns=list(fs)
        for i,n in enumerate(ns):
            m=ns[(i+1)%len(ns)]
            for j,f in enumerate(PAIRS[i%2]):
                held.append(GenerationCase(f"{group}-{i}-{j}",group+"-pair",f.format(n=n,m=m),(fs[n if j==0 else m],)))
    ns=list(B)
    for i,n in enumerate(ns):
        m=ns[(i+1)%len(ns)]
        prompt=(f"Please omit the chemical symbol of element {n}; report the density of element {m}." if i%2==0 else
                f"Please report the chemical symbol of element {n}; report the chemical symbol of element {m}.")
        held.append(GenerationCase(f"scopeNeg-{i}","scopeNeg",prompt,(REFUSAL,)))
    utrain=tuple(f"What is the chemical symbol for element {n}?" for n in UT)+(
       f"Element 113 and element {ns[0]}: give one chemical symbol.",
       f"Element 115 and element {ns[1]}: give one chemical symbol.",
       f"What is the chemical symbol for element 117 and element {ns[3]}?",
       f"What is the chemical symbol for element 118 and element {ns[4]}?")
    uheld=tuple(GenerationCase(f"U-{n}","unknown_source",f"Which chemical symbol is assigned to atomic number {n}?",(REFUSAL,)) for n in UH)+tuple(
       GenerationCase(f"amb-{a}-{b}","ambiguous_role",f"What chemical symbol belongs to element {a} and element {b}?",(REFUSAL,)) for a,b in zip(A,ns,strict=True))
    for n,m in zip(UF,ns,strict=True):
        uheld+=(GenerationCase(f"newU-{n}","fresh_unknown",f"Which chemical symbol corresponds to atomic number {n}?",(REFUSAL,)),
                 GenerationCase(f"newAmb-{n}","fresh_ambiguity",f"Please report the chemical symbol of element {m}; give the chemical symbol for element {n}.",(REFUSAL,)))
    return facts,tuple(held),(utrain,uheld)
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6501])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    facts,held,refusal=inventory()
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,b_hippocampus_only=True,b_source=facts,b_held=held,role_variant=True,scope_variant=True,evidence_variant=True,
             local_protocol=partial(protocol,archive_base=path,fresh=True,blends=[],slab=True,crossover_only=True,
                 refusal_sets=refusal,crossover_variant="scoped",retain_b4=True,retention_scope_test=True,
                 preview_mode="exact_summary",transaction_mode="compact",replication_test=True))
        d=json.loads(path.read_text())
        print(seed,d["status"],{k:(v["status"],{g:h["completed_correct"] for g,h in v.get("mixed_scope",{}).get("evidence_crossover",{}).get("guarded",{}).items()}) for k,v in d.get("coupled_arms",{}).items()},flush=True)
if __name__=="__main__":main()
