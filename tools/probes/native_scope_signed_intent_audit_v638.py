#!/usr/bin/env python3
"""V638 tri-state scope intent audit on fresh actual BPE/VSA contrasts."""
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
from tools.probes.deep_research.native_role_context_guard import fit_context_guard
from tools.probes.deep_research.native_role_clause_scope import locate_scoped_role
from tools.probes.deep_research.native_scope_intent_guard import fit_scope_intent
from tools.probes.native_open_role_v611 import TRAIN,FORMS
from tools.probes.native_role_context_audit_v632 import EXPANDED_FORMS,NEGATIVE_TRAIN
from tools.probes.native_role_scope_contrast_v636 import SCOPE_FORMS,summarize
from tools.probes.deep_research.native_scope_signed_intent import fit_signed_scope_intent,locate_signed_scope

POS=(
 ("Please report the chemical symbol for element {n};",0),
 ("Please report the symbol of element {n}.",0),
 ("Please give the chemical symbol for element {n};",0),
 ("Please give the symbol for element {n}.",0),
 ("Please state the mass of element {m}; report the chemical symbol for element {n}.",1),
 ("Please describe the density of element {m}; report the symbol of element {n}.",1),
 ("Please state the density of element {m}; give the chemical symbol for element {n}.",1),
 ("Please mention the mass of element {m}; give the symbol for element {n}.",1))
NEG=(
 ("Please ignore the chemical symbol for element {n};",0),
 ("Please ignore the symbol of element {n}.",0),
 ("Please do not report the chemical symbol for element {n};",0),
 ("Please do not give the symbol for element {n}.",0),
 ("Please report the mass of element {n}, not its symbol;",0),
 ("Please mention the density of element {n}, not its symbol.",0),
 ("Please report the mass of element {m}; do not report the chemical symbol for element {n}.",1),
 ("Please give the density of element {m}; ignore the symbol for element {n}.",1),
 ("Please mention the mass of element {m}; do not give the chemical symbol for element {n}.",1))
POS=POS+(
 ("Please report the chemical symbol of element {n}.",0),
 ("Please report the symbol of the element with atomic number {n}.",0))
NEG=NEG+(
 ("Please do not report the symbol of element {n}.",0),
 ("Please do not give the chemical symbol of element {n}.",0),
 ("Please mention the density of element {m}; do not report the symbol of element {n}.",1),
 ("Please mention the density of element {m}; do not give the symbol of element {n}.",1),
 ("Please ignore the chemical symbol of element {n}.",0))
FRESH=(55,56,57,58,59,60)
PAIRS=(
 ("Please report the chemical symbol of element {n}; report the atomic mass of element {m}.",
  "Please report the atomic mass of element {n}; report the chemical symbol of element {m}."),
 ("Please report the chemical symbol of element {n}; do not report the chemical symbol of element {m}.",
  "Please do not report the chemical symbol of element {n}; report the chemical symbol of element {m}."),
 ("Please give the symbol for element {n}; do not give the symbol for element {m}.",
  "Please do not give the symbol for element {n}; give the symbol for element {m}."))
NEG_RESERVE=(
 "Please omit the symbol of element {n}; report the density of element {m}.",
 "Please report the chemical symbol of element {n}; report the chemical symbol of element {m}.",
 "Please report the chemical symbol of element {n}; state the chemical symbol of element {m}.",
 "Please report the chemical symbol of element {n} merely as an example; state the mass of element {m}.",
 "Element {n}. Element {m}. What is its chemical symbol?")

def split(v,boundaries):
    tokens=_fingerprints(v);out=[];start=0
    for i,t in enumerate(tokens):
        if t in boundaries:out.append(v[start:i+1]);start=i+1
    if start<len(v):out.append(v[start:])
    return out

def audit(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="v637-scope-intent-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for f in ("vocab.json","merges.txt"):shutil.copyfile(assets/f,target/f)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def vectors(prompt):return torch.stack([core.get_vec64(t) for t in core.encode_text(prompt)]).numpy()
            forms=EXPANDED_FORMS+SCOPE_FORMS
            scoped=[[vectors(f.format(n=n)) for n in TRAIN] for f in forms]
            phase=fit_phase_map(core,[FORMS[0].format(n=n) for n in TRAIN])
            slot,_=fit_role_vectors(np.stack(scoped[0]),phase)
            model=fit_role_anchors(scoped,slot)
            negative=[vectors(f.format(n=n)) for f in NEGATIVE_TRAIN for n in TRAIN]
            guard=fit_context_guard([v for form in scoped for v in form],negative)
            boundaries=sorted({_fingerprints(group[0])[-1] for group in scoped})
            def group(f,idx):
                out=[]
                for i,n in enumerate(TRAIN):
                    m=TRAIN[(i+1)%len(TRAIN)]
                    clauses=split(vectors(f.format(n=n,m=m)),boundaries)
                    if idx>=len(clauses):raise RuntimeError("actual observed training boundary mismatch")
                    out.append(clauses[idx])
                return out
            positives=[group(f,i) for f,i in POS];negative_groups=[group(f,i) for f,i in NEG];neg=[v for form in negative_groups for v in form]
            intent=fit_scope_intent(positives,neg)
            signed=fit_signed_scope_intent(positives,negative_groups)
            train={tuple(core.encode_text(f.format(n=n,m=TRAIN[(i+1)%len(TRAIN)]))) for f in forms+NEGATIVE_TRAIN+tuple(q[0] for q in POS+NEG) for i,n in enumerate(TRAIN)}
            queries=[]
            for i,n in enumerate(FRESH):
                m=FRESH[(i+1)%len(FRESH)]
                for k,forms2 in enumerate(PAIRS):
                    bodies=[f.format(n=n,m=m) for f in forms2]
                    same=collections.Counter(core.encode_text(bodies[0]))==collections.Counter(core.encode_text(bodies[1]))
                    for j,p in enumerate(bodies):queries.append((f"pairs-{k}",f"{k}-{i}",same,p,n if j==0 else m,False,None))
                for k,f in enumerate(NEG_RESERVE):
                    for latent in ((n,m) if k==4 else (None,)):
                        queries.append((f"negative-{k}",f"neg-{k}-{i}-{latent}",False,f.format(n=n,m=m),None,True,latent))
            if any(tuple(core.encode_text(p)) in train for _,_,_,p,_,_,_ in queries):raise RuntimeError("encoded audit overlap")
            rows=[]
            for cohort,pair_id,same,prompt,n,negative,latent in queries:
                ids=core.encode_text(prompt);pieces=[core.decode_token(t) for t in ids];v=vectors(prompt)
                actual=[i for i,piece in enumerate(pieces) if n is not None and piece.strip()==str(n)]
                if not negative and len(actual)!=1:raise RuntimeError("unsupported single BPE filler")
                expected=None if negative else actual[0]
                methods={"prior_scope":locate_scoped_role(v,model,guard,boundaries),
                         "intent_scope":locate_scoped_role(v,model,guard,boundaries,intent_guard=intent),
                         "signed_scope":locate_signed_scope(v,model,guard,boundaries,signed)}
                r=dict(cohort=cohort,pair_id=pair_id,same_token_bag=same,prompt=prompt,token_ids=ids,token_pieces=pieces,
                       expected_position=expected,negative=negative,latent_history_filler=latent,visible_sha=data_sha256(tuple(ids)))
                for k,(pos,receipt) in methods.items():r[k+"_position"]=pos;r[k+"_receipt"]=receipt
                rows.append(r)
            lat=collections.defaultdict(list)
            for r in rows:
                if r["latent_history_filler"] is not None:lat[r["visible_sha"]].append(r)
            if any(len(v)!=2 or v[0]["latent_history_filler"]==v[1]["latent_history_filler"] or
                   any(v[0][m+"_position"]!=v[1][m+"_position"] for m in ("prior_scope","intent_scope","signed_scope")) for v in lat.values()):
                raise RuntimeError("counterbalanced same-input mismatch")
            return dict(seed=seed,input_only=True,release_permitted=False,
                calibration=dict(role_forms=forms,positive_scope_forms=POS,negative_scope_forms=NEG,train_values=TRAIN,
                    phase_pin=data_sha256(phase),observed_boundaries=boundaries,intent_guard=str(intent),signed_guard=str(signed),
                    covered_forms=intent.covered_forms,positive_forms=intent.positive_forms,answer_used=False,heldout_used=False),
                rows=rows,summary={m:summarize(rows,m) for m in ("prior_scope","intent_scope","signed_scope")})
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6315,6317])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        d=audit(seed,a.assets);(a.out/f"seed-{seed}.json").write_text(json.dumps(d,indent=2));print(seed,d["calibration"]["covered_forms"],d["summary"],flush=True)
if __name__=="__main__":main()
