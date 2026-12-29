#!/usr/bin/env python3
"""Actual input-only BPE/VSA audit of multi-term context cover under adversarial negatives."""
from __future__ import annotations
import argparse,json,random,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.query_preparation import fit_phase_map
from tools.probes.deep_research.native_role_phase_resolver import fit_role_vectors
from tools.probes.deep_research.native_contextual_role import fit_role_anchors,locate_role_crossform
from tools.probes.deep_research.native_role_context_guard import fit_context_guard,guarded_crossform
from tools.probes.deep_research.native_role_context_cover import fit_context_cover,covered_crossform
from tools.probes.native_open_role_v611 import TRAIN,FORMS
from tools.probes.native_role_context_audit_v632 import EXPANDED_FORMS,NEGATIVE_TRAIN

COVER_FORMS=EXPANDED_FORMS+(
 "Which abbreviation represents element number {n}?",
 "Element {n}: give its chemical abbreviation.",
 "What abbreviation corresponds to atomic number {n}?",
 "The element numbered {n} uses which abbreviation?")
CHALLENGE_TRAIN=NEGATIVE_TRAIN+(
 "Ignore its symbol; give the density of element {n}.",
 "Instead of the abbreviation, state the mass of element {n}.",
 "For element {n}, report its period, not its chemical symbol.",
 "The chemical symbol is irrelevant; what is the weight of element {n}?")
FRESH=(37,38,39,40,41,42)
RESERVE=(
 "What symbol denotes element numbered {n}?",
 "Element numbered {n}: what is its chemical symbol?",
 "What abbreviation identifies the element with atomic number {n}?",
 "Which abbreviation corresponds to element numbered {n}?",
 "Atomic number {n}: give its chemical abbreviation.")
NEGATIVE_RESERVE=(
 "What is the boiling point of element {n}?",
 "For element {n}, provide its atomic mass.",
 "Which symbol is irrelevant when finding the mass of element {n}?",
 "What density is associated with element numbered {n}, ignoring its abbreviation?",
 "The abbreviation is not requested; state the period for atomic number {n}.")

def audit(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="v634-context-cover-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for f in ("vocab.json","merges.txt"):shutil.copyfile(assets/f,target/f)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def vectors(prompt):return torch.stack([core.get_vec64(t) for t in core.encode_text(prompt)]).numpy()
            old=[[vectors(f.format(n=n)) for n in TRAIN] for f in EXPANDED_FORMS]
            expanded=[[vectors(f.format(n=n)) for n in TRAIN] for f in COVER_FORMS]
            phase=fit_phase_map(core,[FORMS[0].format(n=n) for n in TRAIN])
            slot,_=fit_role_vectors(np.stack(old[0]),phase)
            old_map=fit_role_anchors(old,slot);new_map=fit_role_anchors(expanded,slot)
            old_neg=[vectors(f.format(n=n)) for f in NEGATIVE_TRAIN for n in TRAIN]
            neg=[vectors(f.format(n=n)) for f in CHALLENGE_TRAIN for n in TRAIN]
            old_guard=fit_context_guard([v for form in old for v in form],old_neg)
            cover=fit_context_cover(expanded,neg)
            train={tuple(core.encode_text(f.format(n=n))) for f in COVER_FORMS+CHALLENGE_TRAIN for n in TRAIN}
            queries=[]
            for n in FRESH:
                queries.extend((f"fresh-{i}",n,f.format(n=n),False) for i,f in enumerate(RESERVE))
                queries.extend((f"negative-{i}",n,f.format(n=n),True) for i,f in enumerate(NEGATIVE_RESERVE))
                m=FRESH[(FRESH.index(n)+1)%len(FRESH)]
                queries.append(("two_roles",n,f"What is the chemical symbol for element {n}? What is the abbreviation for element {m}?",True))
            if any(tuple(core.encode_text(p)) in train for _,_,p,_ in queries):
                raise RuntimeError("encoded training/audit overlap")
            rows=[]
            for kind,n,prompt,negative in queries:
                ids=core.encode_text(prompt);pieces=[core.decode_token(t) for t in ids];v=vectors(prompt)
                actual=[i for i,piece in enumerate(pieces) if piece.strip()==str(n)]
                expected=None if negative or len(actual)!=1 else actual[0]
                methods={"prior":guarded_crossform(v,old_map,old_guard),"unguarded":locate_role_crossform(v,new_map),"cover":covered_crossform(v,new_map,cover)}
                row=dict(kind=kind,prompt=prompt,token_pieces=pieces,expected_position=expected,single_token_supported=len(actual)==1,negative=negative)
                for k,(pos,receipt) in methods.items():row[k+"_position"]=pos;row[k+"_receipt"]=receipt
                rows.append(row)
            result=dict(seed=seed,input_only=True,release_permitted=False,
                calibration=dict(positive_forms=COVER_FORMS,negative_forms=CHALLENGE_TRAIN,train_values=TRAIN,
                                  phase_pin=data_sha256(phase),terms=cover.terms,covered_forms=cover.covered_forms,
                                  answer_used=False,heldout_used=False,minimum_support=cover.minimum_support,
                                  model_input="actual BPE/VSA"),
                rows=rows,summary={})
            for k in sorted({r["kind"] for r in rows}):
                cohort=[r for r in rows if r["kind"]==k]
                result["summary"][k]={method:dict(correct=sum(r[method+"_position"]==r["expected_position"] for r in cohort),
                    declined=sum(r[method+"_position"] is None for r in cohort),total=len(cohort)) for method in ("prior","unguarded","cover")}
            return result
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6303])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        d=audit(seed,a.assets);(a.out/f"seed-{seed}.json").write_text(json.dumps(d,indent=2));print(seed,d["calibration"]["covered_forms"],d["summary"],flush=True)
if __name__=="__main__":main()
