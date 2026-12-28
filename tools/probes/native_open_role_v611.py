#!/usr/bin/env python3
"""Actual public BPE/VSA input audit: train-only contextual open role anchors."""
from __future__ import annotations
import argparse,json,random,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.query_preparation import fit_phase_map,phase_innovations
from tools.probes.deep_research.native_role_phase_resolver import fit_role_vectors,resolve_role_phase
from tools.probes.deep_research.native_contextual_role import fit_role_anchors,locate_role

TRAIN=(113,114,115,116,117,118)
NEW=(20,29,35,47,53,82)
FORMS=("What is the chemical symbol for element {n}?",
       "Element {n}: state its chemical symbol.",
       "State the symbol for atomic number {n}.",
       "For element {n}, report its symbol.",
       "The element with atomic number {n} has what symbol?")
RESERVE=("Identify the symbol of the element with atomic number {n}.",
         "What chemical symbol identifies element number {n}?",
         "For atomic number {n}, write the symbol.",
         "Give the symbol associated with element {n}.")
def audit(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="v611-open-role-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for n in ("vocab.json","merges.txt"):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def vectors(prompt):return torch.stack([core.get_vec64(t) for t in core.encode_text(prompt)]).numpy()
            forms=[[vectors(f.format(n=n)) for n in TRAIN] for f in FORMS]
            phase=fit_phase_map(core,[FORMS[0].format(n=n) for n in TRAIN])
            slot,known=fit_role_vectors(np.stack(forms[0]),phase)
            model=fit_role_anchors(forms,slot)
            rows=[]
            for n in NEW:
                qs=[(f"new-{i}",f.format(n=n),False) for i,f in enumerate(RESERVE)]
                m=NEW[(NEW.index(n)+1)%len(NEW)]
                qs.extend([("two-roles",f"What is the chemical symbol for element {n}? What is the chemical symbol for element {m}?",True),
                           ("unrelated",f"The sum of {n} and {m} is requested.",True)])
                for kind,prompt,negative in qs:
                    ids=core.encode_text(prompt);pieces=[core.decode_token(t) for t in ids];v=vectors(prompt)
                    actual=[i for i,piece in enumerate(pieces) if piece.strip()==str(n)]
                    expected=None if negative or len(actual)!=1 else actual[0]
                    _,shift=phase_innovations(v,phase);stock=slot+shift
                    known_result,known_info=resolve_role_phase(v,phase,slot,known)
                    open_pos,info=locate_role(v,model)
                    rows.append(dict(kind=kind,prompt=prompt,token_pieces=pieces,expected_position=expected,
                                     single_token_supported=len(actual)==1,negative=negative,stock_position=stock,
                                     known_position=known_info.get("observed_position"),open_position=open_pos,
                                     open_receipt=info))
            result=dict(seed=seed,untrained_input_audit=True,source_calibration=dict(forms=FORMS,train_values=TRAIN,
                                  phase_pin=data_sha256(phase),role_model=str(model),answer_used=False),
                        rows=rows,summary={},release_permitted=False)
            for k in sorted({r["kind"] for r in rows}):
                cohort=[r for r in rows if r["kind"]==k]
                result["summary"][k]={method:dict(correct=sum(r[method+"_position"]==r["expected_position"] for r in cohort),
                     declined=sum(r[method+"_position"] is None for r in cohort),total=len(cohort)) for method in ("stock","known","open")}
            return result
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6111,6113])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        r=audit(seed,a.assets);(a.out/f"seed-{seed}.json").write_text(json.dumps(r,indent=2)+"\n");print(seed,r["summary"],flush=True)
if __name__=="__main__":main()
