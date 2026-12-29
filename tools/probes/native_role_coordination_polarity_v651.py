#!/usr/bin/env python3
"""Actual BPE/VSA input-only same-bag learned polarity reversals."""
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
from tools.probes.deep_research.native_role_coordination_polarity import fit_coordination_polarity,locate_coordination_polarity
from tools.probes.native_open_role_v611 import TRAIN,FORMS
from tools.probes.native_role_context_audit_v632 import EXPANDED_FORMS,NEGATIVE_TRAIN

AMB=(
 "Which chemical symbol identifies element {n} and element {m}?",
 "Please state the chemical symbol of element {n} and element {m}.")
FIRST=(
 "Which chemical symbol identifies element {n} but not element {m}?",
 "Please state the chemical symbol of element {n} but not element {m}.")
SECOND=(
 "Which chemical symbol identifies not element {n} but element {m}?",
 "Please state the chemical symbol of not element {n} but element {m}.")
HELD_PAIRS=(
 ("What chemical symbol belongs to element {n} but not element {m}?",
  "What chemical symbol belongs to not element {n} but element {m}?"),
 ("Please give the chemical symbol for element {n} but not element {m}.",
  "Please give the chemical symbol for not element {n} but element {m}."))
NONUNIQUE={
 "ambiguous":("What chemical symbol belongs to element {n} and element {m}?","Please give the chemical symbol for element {n} and element {m}."),
 "unseen_operator":("Which chemical symbol belongs to either element {n} or element {m}?",
                    "Which chemical symbol belongs to neither element {n} nor element {m}?"),
 "unrelated":("Which atomic mass belongs to element {n} but not element {m}?",
              "Which atomic mass belongs to not element {n} but element {m}?")
}
VALUES=tuple(zip(range(61,67),range(67,73),strict=True))
def audit(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="v651-polarity-") as tmp:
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
            model=fit_coordination_polarity([group(f) for f in AMB],[group(f) for f in FIRST],[group(f) for f in SECOND])
            train={tuple(core.encode_text(f.format(n=n,m=m))) for f in AMB+FIRST+SECOND for n,m in combos}
            rows=[]
            for i,(n,m) in enumerate(VALUES):
                for k,forms2 in enumerate(HELD_PAIRS):
                    qs=[f.format(n=n,m=m) for f in forms2]
                    same=collections.Counter(core.encode_text(qs[0]))==collections.Counter(core.encode_text(qs[1]))
                    for z,q in enumerate(qs):
                        ids=core.encode_text(q);v=vectors(q);pieces=[core.decode_token(t) for t in ids]
                        expected=[j for j,t in enumerate(pieces) if t.strip()==str(n if z==0 else m)]
                        if len(expected)!=1 or tuple(ids) in train:raise RuntimeError("unqualified polarity contrast")
                        b,br=guarded_crossform(v,role,guard);p,r=locate_coordination_polarity(v,model,guard)
                        rows.append(dict(cohort="polarity",pair_id=f"{i}-{k}",same_token_bag=same,prompt=q,token_ids=ids,
                            expected_position=expected[0],baseline_position=b,baseline_status=br["status"],position=p,receipt=r))
                for cohort,fs in NONUNIQUE.items():
                    for f in fs:
                        q=f.format(n=n,m=m);ids=core.encode_text(q);v=vectors(q);b,br=guarded_crossform(v,role,guard)
                        if tuple(ids) in train:raise RuntimeError("train/held overlap")
                        p,r=locate_coordination_polarity(v,model,guard)
                        rows.append(dict(cohort=cohort,pair_id=None,same_token_bag=False,prompt=q,token_ids=ids,
                                         expected_position=None,baseline_position=b,baseline_status=br["status"],position=p,receipt=r))
            summary={}
            for cohort in ("polarity",*NONUNIQUE):
                g=[x for x in rows if x["cohort"]==cohort]
                summary[cohort]=dict(total=len(g),baseline_correct=sum(x["baseline_position"]==x["expected_position"] for x in g),
                    polarity_correct=sum(x["position"]==x["expected_position"] for x in g),
                    statuses=dict(collections.Counter(x["receipt"]["status"] for x in g)))
            pairs=collections.defaultdict(list)
            for x in rows:
                if x["pair_id"] is not None and x["same_token_bag"]:pairs[x["pair_id"]].append(x)
            summary["exact_bag_pairs"]=dict(total=len(pairs),baseline_both=sum(len(v)==2 and all(x["baseline_position"]==x["expected_position"] for x in v) for v in pairs.values()),
                 polarity_both=sum(len(v)==2 and all(x["position"]==x["expected_position"] for x in v) for v in pairs.values()))
            return dict(seed=seed,input_only=True,release_permitted=False,answer_used=False,B_filler_used=False,heldout_used=False,
                        calibration=dict(ambiguous=AMB,first=FIRST,second=SECOND,train_values=TRAIN,train_combinations=combos,model=str(model),guard=str(guard)),
                        rows=rows,summary=summary)
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6511,6513])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        r=audit(seed,a.assets);(a.out/f"seed-{seed}.json").write_text(json.dumps(r,indent=2));print(seed,r["summary"],flush=True)
if __name__=="__main__":main()
