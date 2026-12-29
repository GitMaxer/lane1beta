#!/usr/bin/env python3
"""Actual input-only same-BPE-bag role-binding and ambiguity contrasts."""
from __future__ import annotations
import argparse,collections,json,random,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.query_preparation import fit_phase_map
from tools.probes.deep_research.native_role_phase_resolver import fit_role_vectors
from tools.probes.deep_research.native_contextual_role import fit_role_anchors,_fingerprints
from tools.probes.deep_research.native_role_context_guard import fit_context_guard,guarded_crossform
from tools.probes.deep_research.native_role_clause_scope import locate_scoped_role
from tools.probes.native_open_role_v611 import TRAIN,FORMS
from tools.probes.native_role_context_audit_v632 import EXPANDED_FORMS,NEGATIVE_TRAIN

SCOPE_FORMS=(
 "Please report the chemical symbol for element {n};",
 "report the chemical symbol for element {n}.",
 "Please give the chemical symbol for element {n};",
 "give the chemical symbol for element {n}.")
FRESH=(37,38,39,40,41,42)
PAIR_FORMS=(
 ("Please report the chemical symbol for element {n}; report the mass of element {m}.",
  "Please report the mass of element {n}; report the chemical symbol for element {m}."),
 ("Please give the chemical symbol for element {n}; give the density for element {m}.",
  "Please give the density for element {n}; give the chemical symbol for element {m}."),
 ("Please use element {m} as an example; give the chemical symbol for element {n}.",
  "Please use element {n} as an example; give the chemical symbol for element {m}."))
NEG=("Please ignore the chemical symbol for element {n}; report the mass of element {m}.",
     "Please report the chemical symbol for element {n}; report the chemical symbol for element {m}.",
     "Element {n}. Element {m}. What is its chemical symbol?")

def summarize(rows,method):
    groups=collections.defaultdict(list)
    for r in rows:groups[r["pair_id"]].append(r)
    result={}
    for cohort in sorted({r["cohort"] for r in rows}):
        rr=[r for r in rows if r["cohort"]==cohort]
        ss=[v for v in groups.values() if len(v)==2 and v[0]["cohort"]==cohort and v[0]["same_token_bag"]]
        result[cohort]=dict(correct=sum(r[method+"_position"]==r["expected_position"] for r in rr),total=len(rr),
            declined=sum(r[method+"_position"] is None for r in rr),
            wrong_nonempty=sum(r[method+"_position"] is not None and r[method+"_position"]!=r["expected_position"] for r in rr),
            exact_bag_pairs=len(ss),both_correct=sum(all(r[method+"_position"]==r["expected_position"] for r in v) for v in ss),
            one_correct=sum(sum(r[method+"_position"]==r["expected_position"] for r in v)==1 for v in ss))
    return result

def audit(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="v636-role-scope-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for f in ("vocab.json","merges.txt"):shutil.copyfile(assets/f,target/f)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def vectors(prompt):return torch.stack([core.get_vec64(t) for t in core.encode_text(prompt)]).numpy()
            old=[[vectors(f.format(n=n)) for n in TRAIN] for f in EXPANDED_FORMS]
            scoped=old+[[vectors(f.format(n=n)) for n in TRAIN] for f in SCOPE_FORMS]
            phase=fit_phase_map(core,[FORMS[0].format(n=n) for n in TRAIN])
            slot,_=fit_role_vectors(np.stack(old[0]),phase)
            old_map=fit_role_anchors(old,slot);scope_map=fit_role_anchors(scoped,slot)
            negative=[vectors(f.format(n=n)) for f in NEGATIVE_TRAIN for n in TRAIN]
            global_guard=fit_context_guard([v for form in old for v in form],negative)
            scope_guard=fit_context_guard([v for form in scoped for v in form],negative)
            # Punctuation boundary identities from actual source clauses, no
            # hidden episode or label. This is observed-cue segmentation, not
            # a learned latent boundary detector.
            boundaries=sorted({_fingerprints(form[0])[-1] for form in scoped})
            train={tuple(core.encode_text(f.format(n=n))) for f in EXPANDED_FORMS+SCOPE_FORMS+NEGATIVE_TRAIN for n in TRAIN}
            queries=[]
            for i,n in enumerate(FRESH):
                m=FRESH[(i+1)%len(FRESH)]
                for k,forms in enumerate(PAIR_FORMS):
                    bodies=[f.format(n=n,m=m) for f in forms]
                    seqs=[core.encode_text(p) for p in bodies]
                    same=collections.Counter(seqs[0])==collections.Counter(seqs[1])
                    for j,p in enumerate(bodies):
                        queries.append((f"pairs-{k}",f"{k}-{i}",same,p,n if j==0 else m,False,None))
                for k,f in enumerate(NEG):
                    p=f.format(n=n,m=m)
                    # Cue-free identical visible input, counterbalanced latent
                    # histories cannot be identifiable to any input-only rule.
                    for latent in ((n,m) if k==2 else (None,)):
                        queries.append((f"negative-{k}",f"neg-{k}-{i}-{latent}",False,p,None,True,latent))
            if any(tuple(core.encode_text(p)) in train for _,_,_,p,_,_,_ in queries):
                raise RuntimeError("encoded training/audit overlap")
            rows=[]
            for cohort,pair_id,same,prompt,n,negative,latent in queries:
                ids=core.encode_text(prompt);pieces=[core.decode_token(t) for t in ids];v=vectors(prompt)
                actual=[i for i,piece in enumerate(pieces) if n is not None and piece.strip()==str(n)]
                if not negative and len(actual)!=1:raise RuntimeError("unsupported single BPE filler")
                expected=None if negative else actual[0]
                methods={"prior":guarded_crossform(v,old_map,global_guard),
                         "expanded_global":guarded_crossform(v,scope_map,scope_guard),
                         "scoped":locate_scoped_role(v,scope_map,scope_guard,boundaries)}
                row=dict(cohort=cohort,pair_id=pair_id,same_token_bag=same,prompt=prompt,token_ids=ids,token_pieces=pieces,
                         expected_position=expected,negative=negative,latent_history_filler=latent,
                         visible_sha=data_sha256(tuple(ids)))
                for k,(pos,receipt) in methods.items():row[k+"_position"]=pos;row[k+"_receipt"]=receipt
                rows.append(row)
            # Exact identical inputs and exact model outputs required for both
            # counterbalanced latent histories. Safe outcome is decline, not
            # recovering a latent pairing from unavailable evidence.
            latent_rows=[r for r in rows if r["latent_history_filler"] is not None]
            g=collections.defaultdict(list)
            for r in latent_rows:g[r["visible_sha"]].append(r)
            if any(len(v)!=2 or v[0]["latent_history_filler"]==v[1]["latent_history_filler"] or
                   any(v[0][m+"_position"]!=v[1][m+"_position"] for m in ("prior","expanded_global","scoped")) for v in g.values()):
                raise RuntimeError("counterbalanced same-input mismatch")
            return dict(seed=seed,input_only=True,release_permitted=False,
                calibration=dict(forms=EXPANDED_FORMS+SCOPE_FORMS,negative_forms=NEGATIVE_TRAIN,train_values=TRAIN,
                  phase_pin=data_sha256(phase),observed_boundaries=boundaries,answer_used=False,heldout_used=False,
                  model_input="actual BPE/VSA",latent_histories_visible_to_model=False),
                rows=rows,summary={m:summarize(rows,m) for m in ("prior","expanded_global","scoped")})
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6307,6309])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        d=audit(seed,a.assets);(a.out/f"seed-{seed}.json").write_text(json.dumps(d,indent=2));print(seed,d["summary"],flush=True)
if __name__=="__main__":main()
