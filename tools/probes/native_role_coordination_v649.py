#!/usr/bin/env python3
"""Actual input-only A contrast learned coordination/exclusion, fresh BPE/VSA."""
from __future__ import annotations
import argparse,collections,json,random,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.cognition.language.query_preparation import fit_phase_map
from tools.probes.deep_research.native_role_phase_resolver import fit_role_vectors
from tools.probes.deep_research.native_contextual_role import fit_role_anchors
from tools.probes.deep_research.native_role_context_guard import fit_context_guard,guarded_crossform
from tools.probes.deep_research.native_role_coordination import fit_coordination,locate_coordination
from tools.probes.native_open_role_v611 import TRAIN,FORMS
from tools.probes.native_role_context_audit_v632 import EXPANDED_FORMS,NEGATIVE_TRAIN

POS=(
 "Which chemical symbol identifies element {n} and element {m}?",
 "Element {n} and element {m}: indicate one chemical symbol.",
 "Which chemical symbol corresponds to atomic number {n} and atomic number {m}?")
NEG=(
 "Which chemical symbol identifies element {n} but not element {m}?",
 "Element {n}, not element {m}: indicate one chemical symbol.",
 "Which chemical symbol corresponds to atomic number {n} but not atomic number {m}?")
RESERVE={
 "ambiguous":(
 "What chemical symbol belongs to element {n} and element {m}?",
 "Which chemical symbol applies to element {n} and element {m}?",
 "Element {n} and element {m}: find one chemical symbol.",
 "What chemical symbol belongs to atomic number {n} and atomic number {m}?"),
 "exclusion":(
 "What chemical symbol belongs to element {n} but not element {m}?",
 "Element {n}, not element {m}: find one chemical symbol.",
 "What chemical symbol belongs to atomic number {n} but not atomic number {m}?"),
 "single":("Which chemical symbol corresponds to atomic number {n}?",),
 "unrelated":("Which atomic mass belongs to element {n} and element {m}?",
              "Element {n} and element {m}: give their density."),
 "unseen_operator":("Which chemical symbol belongs to either element {n} or element {m}?",
                    "Which chemical symbol belongs to element {n} versus element {m}?")
}
PAIRS=((27,55),(28,56),(34,57),(36,58),(37,59),(38,60))
def audit(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="v649-coordination-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for f in ("vocab.json","merges.txt"):shutil.copyfile(assets/f,target/f)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def vectors(p):return torch.stack([core.get_vec64(t) for t in core.encode_text(p)]).numpy()
            forms=[[vectors(f.format(n=n)) for n in TRAIN] for f in EXPANDED_FORMS]
            phase=fit_phase_map(core,[FORMS[0].format(n=n) for n in TRAIN]);slot,_=fit_role_vectors(np.stack(forms[0]),phase)
            role=fit_role_anchors(forms,slot)
            guard=fit_context_guard([v for group in forms for v in group],
                         [vectors(f.format(n=n)) for f in NEGATIVE_TRAIN for n in TRAIN])
            combos=[(n,m) for n in TRAIN[:3] for m in TRAIN[3:]]
            def group(f):return [vectors(f.format(n=n,m=m)) for n,m in combos]
            model=fit_coordination([group(f) for f in POS],[group(f) for f in NEG])
            train={tuple(core.encode_text(f.format(n=n,m=m))) for f in POS+NEG for n,m in combos}
            rows=[]
            for cohort,fs in RESERVE.items():
                for j,f in enumerate(fs):
                    for n,m in PAIRS:
                        q=f.format(n=n,m=m);ids=core.encode_text(q)
                        if tuple(ids) in train:raise RuntimeError("train/held overlap")
                        v=vectors(q);p,r=guarded_crossform(v,role,guard);c=locate_coordination(v,model,guard)
                        pieces=[core.decode_token(t) for t in ids];expected=[i for i,x in enumerate(pieces) if x.strip() in (str(n),str(m))]
                        if cohort in ("ambiguous","exclusion") and len(expected)!=2:raise RuntimeError("unqualified distinct input roles")
                        rows.append(dict(cohort=cohort,form=j,prompt=q,token_ids=ids,expected_roles=expected,baseline_pos=p,baseline_status=r["status"],coordination=c))
            summary={}
            for cohort in RESERVE:
                g=[x for x in rows if x["cohort"]==cohort]
                correct=(lambda x:x["coordination"]["status"]==cohort and x["expected_roles"] in [list(v) for v in x["coordination"][cohort+"_pairs"]]) if cohort in ("ambiguous","exclusion") else lambda x:x["coordination"]["status"] not in ("ambiguous","exclusion")
                summary[cohort]=dict(total=len(g),baseline_unique=sum(x["baseline_pos"] is not None for x in g),coordination_correct=sum(correct(x) for x in g),
                    false_ambiguity=sum(x["coordination"]["status"]=="ambiguous" for x in g) if cohort!="ambiguous" else 0,
                    statuses=dict(collections.Counter(x["coordination"]["status"] for x in g)))
            return dict(seed=seed,input_only=True,release_permitted=False,answer_used=False,B_filler_used=False,heldout_used=False,
                        calibration=dict(positive=POS,negative=NEG,train_values=TRAIN,train_combinations=combos,model=str(model),guard=str(guard)),
                        rows=rows,summary=summary)
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6491,6493])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        r=audit(seed,a.assets);(a.out/f"seed-{seed}.json").write_text(json.dumps(r,indent=2));print(seed,r["summary"],flush=True)
if __name__=="__main__":main()
