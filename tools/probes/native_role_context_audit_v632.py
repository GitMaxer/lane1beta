#!/usr/bin/env python3
"""V632 actual BPE/VSA input audit, A-only context contrasts, no answer label fitting."""
from __future__ import annotations
import argparse,json,random,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.query_preparation import fit_phase_map
from tools.probes.deep_research.native_role_phase_resolver import fit_role_vectors,resolve_role_phase
from tools.probes.deep_research.native_contextual_role import fit_role_anchors,locate_role_crossform,locate_role
from tools.probes.deep_research.native_role_context_guard import fit_context_guard,guarded_crossform
from tools.probes.native_open_role_v611 import TRAIN,FORMS
from tools.probes.deep_research.native_form_replay_inventory import RESERVE_FORMS

EXPANDED_FORMS=FORMS+(
 "Element number {n} is indicated by which chemical symbol?",
 "For the element numbered {n}, give its chemical symbol.",
 "The element whose atomic number is {n} has which symbol?",
 "Which chemical symbol corresponds to atomic number {n}?",
 "For atomic number {n}, identify its symbol.",
 "For element {n}, provide the chemical symbol.",
 "Give the symbol of the chemical element with atomic number {n}.")
NEGATIVE_TRAIN=(
 "What is the atomic mass of element {n}?",
 "Element {n}: state its density.",
 "For the element numbered {n}, give its name.",
 "The element whose atomic number is {n} has which atomic weight?",
 "Which period contains atomic number {n}?")
DEV_FORMS=("Chemical element {n} is represented by what symbol?",
 "Which chemical symbol is used for element numbered {n}?",
 "Which symbol identifies the element with atomic number {n}?")
NEW_FORMS=RESERVE_FORMS+("Which abbreviation represents element {n}?",
 "What is the symbol of element number {n} in chemistry?")
DEV=(14,22,24,25,27,34)
NEW=(19,21,23,26,31,32)
NEGATIVE_RESERVE=("What is the density of element {n}?",
 "Determine the mass of the element with atomic number {n}.",
 "For atomic number {n}, identify its period.",
 "Which period contains the element numbered {n}?")

def audit(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="v632-input-context-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for f in ("vocab.json","merges.txt"):shutil.copyfile(assets/f,target/f)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def vectors(prompt):return torch.stack([core.get_vec64(t) for t in core.encode_text(prompt)]).numpy()
            base=[[vectors(f.format(n=n)) for n in TRAIN] for f in FORMS]
            expanded=[[vectors(f.format(n=n)) for n in TRAIN] for f in EXPANDED_FORMS]
            phase=fit_phase_map(core,[FORMS[0].format(n=n) for n in TRAIN])
            slot,known=fit_role_vectors(np.stack(base[0]),phase)
            old_map=fit_role_anchors(base,slot)
            new_map=fit_role_anchors(expanded,slot)
            negative=[vectors(f.format(n=n)) for f in NEGATIVE_TRAIN for n in TRAIN]
            guard=fit_context_guard([v for form in expanded for v in form],negative)
            training_prompts={tuple(core.encode_text(f.format(n=n))) for f in EXPANDED_FORMS+NEGATIVE_TRAIN for n in TRAIN}
            queries=[]
            for n in DEV:
                queries.extend((f"dev-{i}",n,f.format(n=n),False) for i,f in enumerate(DEV_FORMS))
            for n in NEW:
                queries.extend((f"fresh-{i}",n,f.format(n=n),False) for i,f in enumerate(NEW_FORMS))
                queries.extend((f"negative-{i}",n,f.format(n=n),True) for i,f in enumerate(NEGATIVE_RESERVE))
                m=NEW[(NEW.index(n)+1)%len(NEW)]
                queries.append(("two_roles",n,f"What is the chemical symbol for element {n}? What is the chemical symbol for element {m}?",True))
            if any(tuple(core.encode_text(p)) in training_prompts for _,_,p,_ in queries):
                raise RuntimeError("encoded training/audit overlap")
            rows=[]
            for kind,n,prompt,negative in queries:
                ids=core.encode_text(prompt);pieces=[core.decode_token(t) for t in ids];v=vectors(prompt)
                actual=[i for i,piece in enumerate(pieces) if piece.strip()==str(n)]
                supported=len(actual)==1
                expected=None if negative or not supported else actual[0]
                _,k=resolve_role_phase(v,phase,slot,known)
                pi,ri=locate_role_crossform(v,old_map)
                pj,rj=locate_role_crossform(v,new_map)
                pg,rg=guarded_crossform(v,new_map,guard)
                pa,ra=locate_role(v,old_map)
                pea,rea=guarded_crossform(v,new_map,guard,policy="aligned")
                rows.append(dict(kind=kind,prompt=prompt,token_pieces=pieces,expected_position=expected,
                    single_token_supported=supported,negative=negative,known_position=k.get("observed_position"),
                    original_position=pi,expanded_position=pj,guarded_position=pg,
                    original_receipt=ri,expanded_receipt=rj,guarded_receipt=rg,
                    aligned_position=pa,guarded_aligned_position=pea,aligned_receipt=ra,guarded_aligned_receipt=rea))
            result=dict(seed=seed,input_only=True,release_permitted=False,
                calibration=dict(base_forms=FORMS,expanded_forms=EXPANDED_FORMS,negative_training_forms=NEGATIVE_TRAIN,
                    train_values=TRAIN,phase_pin=data_sha256(phase),marker_count=len(guard.markers),guard=str(guard),
                    answer_used=False,heldout_used=False,model_input="actual BPE/VSA"),rows=rows,summary={})
            for k in sorted({r["kind"] for r in rows}):
                cohort=[r for r in rows if r["kind"]==k]
                result["summary"][k]={method:dict(correct=sum(r[method+"_position"]==r["expected_position"] for r in cohort),
                    declined=sum(r[method+"_position"] is None for r in cohort),total=len(cohort)) for method in ("known","original","expanded","guarded","aligned","guarded_aligned")}
            return result
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6297])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        d=audit(seed,a.assets);(a.out/f"seed-{seed}.json").write_text(json.dumps(d,indent=2));print(seed,d["calibration"]["marker_count"],d["summary"],flush=True)
if __name__=="__main__":main()
