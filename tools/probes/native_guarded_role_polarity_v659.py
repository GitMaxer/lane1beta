#!/usr/bin/env python3
"""Actual BPE/VSA polarity guard, plain but and conflicting negation controls."""
from __future__ import annotations
import argparse,collections,json,random,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from tools.probes.deep_research.native_role_context_guard import fit_context_guard
from tools.probes.deep_research.native_role_coordination_polarity import locate_coordination_polarity
from tools.probes.deep_research.native_guarded_role_polarity import fit_guarded_polarity,locate_guarded_polarity
from tools.probes.native_open_role_v611 import TRAIN
from tools.probes.native_role_context_audit_v632 import EXPANDED_FORMS,NEGATIVE_TRAIN
from tools.probes.native_role_coordination_polarity_v651 import AMB,FIRST,SECOND,HELD_PAIRS,NONUNIQUE
VALUES=tuple(zip(range(73,79),range(80,86),strict=True))
EXTRA={
 "plain_but":("What chemical symbol belongs to element {n} but element {m}?","Please give the chemical symbol for element {n} but element {m}."),
 "double_negative":("What chemical symbol belongs to not element {n} but not element {m}?","Please give the chemical symbol for not element {n} but not element {m}."),
 "negative_and":("What chemical symbol belongs to not element {n} and element {m}?","Please give the chemical symbol for not element {n} and element {m}.")
}
def audit(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="v659-guarded-polarity-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for f in ("vocab.json","merges.txt"):shutil.copyfile(assets/f,target/f)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def vectors(p):return torch.stack([core.get_vec64(t) for t in core.encode_text(p)]).numpy()
            forms=[[vectors(f.format(n=n)) for n in TRAIN] for f in EXPANDED_FORMS]
            guard=fit_context_guard([v for group in forms for v in group],
                         [vectors(f.format(n=n)) for f in NEGATIVE_TRAIN for n in TRAIN])
            combos=[(n,m) for n in TRAIN[:3] for m in TRAIN[3:]]
            def group(f):return [vectors(f.format(n=n,m=m)) for n,m in combos]
            model=fit_guarded_polarity([group(f) for f in AMB],[group(f) for f in FIRST],[group(f) for f in SECOND])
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
                        b,br=locate_coordination_polarity(v,model.base,guard);p,r=locate_guarded_polarity(v,model,guard)
                        rows.append(dict(cohort="polarity",pair_id=f"{i}-{k}",same_token_bag=same,prompt=q,token_ids=ids,
                            expected_position=expected[0],baseline_position=b,baseline_status=br["status"],position=p,receipt=r))
                for cohort,fs in {**NONUNIQUE,**EXTRA}.items():
                    for f in fs:
                        q=f.format(n=n,m=m);ids=core.encode_text(q);v=vectors(q)
                        if tuple(ids) in train:raise RuntimeError("train/held overlap")
                        b,br=locate_coordination_polarity(v,model.base,guard);p,r=locate_guarded_polarity(v,model,guard)
                        rows.append(dict(cohort=cohort,pair_id=None,same_token_bag=False,prompt=q,token_ids=ids,
                                         expected_position=None,baseline_position=b,baseline_status=br["status"],position=p,receipt=r))
            summary={}
            for cohort in ("polarity",*NONUNIQUE,*EXTRA):
                g=[x for x in rows if x["cohort"]==cohort]
                summary[cohort]=dict(total=len(g),baseline_correct=sum(x["baseline_position"]==x["expected_position"] for x in g),
                    guarded_correct=sum(x["position"]==x["expected_position"] for x in g),statuses=dict(collections.Counter(x["receipt"]["status"] for x in g)))
            pairs=collections.defaultdict(list)
            for x in rows:
                if x["pair_id"] is not None and x["same_token_bag"]:pairs[x["pair_id"]].append(x)
            summary["exact_bag_pairs"]=dict(total=len(pairs),baseline_both=sum(len(v)==2 and all(x["baseline_position"]==x["expected_position"] for x in v) for v in pairs.values()),
                 guarded_both=sum(len(v)==2 and all(x["position"]==x["expected_position"] for x in v) for v in pairs.values()))
            return dict(seed=seed,input_only=True,release_permitted=False,answer_used=False,B_filler_used=False,heldout_used=False,
                        calibration=dict(ambiguous=AMB,first=FIRST,second=SECOND,train_values=TRAIN,train_combinations=combos,model=str(model),guard=str(guard)),
                        rows=rows,summary=summary)
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6591,6593])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        r=audit(seed,a.assets);(a.out/f"seed-{seed}.json").write_text(json.dumps(r,indent=2));print(seed,r["summary"],flush=True)
if __name__=="__main__":main()
