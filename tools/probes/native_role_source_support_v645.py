#!/usr/bin/env python3
"""Actual BPE/VSA source support vs bag membership on held scope reversals."""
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
from tools.probes.deep_research.native_scope_signed_intent import fit_signed_scope_intent,locate_signed_scope
from tools.probes.native_open_role_v611 import TRAIN,FORMS
from tools.probes.native_role_context_audit_v632 import EXPANDED_FORMS,NEGATIVE_TRAIN,DEV_FORMS,NEW_FORMS
from tools.probes.native_role_scope_contrast_v636 import SCOPE_FORMS
from tools.probes.native_scope_signed_intent_audit_v638 import POS,NEG,split
from tools.probes.deep_research.native_role_source_support import RoleSource,RoleSourceInventory

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"reports/research/native_b4_retention_v641/seed-6297.json"
UNKNOWN=(55,56,57,58,59,60)
PAIRS=(
 ("Please report the chemical symbol of element {n}; report the atomic mass of element {m}.",
  "Please report the atomic mass of element {n}; report the chemical symbol of element {m}."),
 ("Please give the symbol for element {n}; do not give the symbol for element {m}.",
  "Please do not give the symbol for element {n}; give the symbol for element {m}."))
AMB=(
 "Please report the chemical symbol of element {n}; report the chemical symbol of element {m}.",
 "Please report the chemical symbol of element {n}; state the chemical symbol of element {m}.",
 "Please omit the chemical symbol of element {n}; report the density of element {m}.",
 "What is the density of element {n}?")

def audit(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    source=json.loads(SOURCE.read_text())
    # Only archived source metadata and canonical input prompts are read by
    # the mechanism; actual answer strings are never consumed here.
    heads={str(r["key"][0]):r["version"] for label in ("A","B") for r in source[label+"_source_observations"]}
    # V641 A observation journal has four explicit revisions. Interpret
    # its actual ordered observation receipts as the last active head for
    # each distinct key, not multiple simultaneous conflicting sources.
    A=tuple(dict.fromkeys(int(x["key"][0]) for x in source["A_source_observations"]))
    B=tuple(dict.fromkeys(int(x["key"][0]) for x in source["B_source_observations"]))
    if set(A)&set(B) or (set(A)|set(B))&set(UNKNOWN) or len(A)!=6 or len(B)!=6:
        raise ValueError("unqualified source/lifecycle inventory")
    with tempfile.TemporaryDirectory(prefix="v645-support-") as tmp:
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
            signed=fit_signed_scope_intent([group(f,i) for f,i in POS],[group(f,i) for f,i in NEG])
            # A-only fitted canonical variable slot; B prompt supplies only
            # observed identity and archived version head, no symbol answer.
            def role_source(n):
                t=_fingerprints(vectors(FORMS[0].format(n=n)))[slot]
                return RoleSource(str(n),t,heads[str(n)])
            a=[role_source(n) for n in A];b=[role_source(n) for n in B]
            if len({r.role for r in a+b})!=len(a+b):raise RuntimeError("unexpected actual source identity alias")
            conflict=RoleSource("deliberate-alias",b[0].role,"f"*64)
            views={"A":RoleSourceInventory.from_rows(a),"AB":RoleSourceInventory.from_rows(a+b),
                   "retractB":RoleSourceInventory.from_rows(a+b[1:]),"conflictB":RoleSourceInventory.from_rows(a+b+[conflict])}
            rows=[]
            training={tuple(core.encode_text(f.format(n=n,m=TRAIN[(i+1)%len(TRAIN)]))) for f in forms+NEGATIVE_TRAIN+tuple(q[0] for q in POS+NEG) for i,n in enumerate(TRAIN)}
            queries=[]
            for cohort,values in (("A",A),("B",B),("U",UNKNOWN)):
                for n in values:
                    for j,f in enumerate(DEV_FORMS+NEW_FORMS):
                        queries.append((f"{cohort}-single-{j}",None,False,f.format(n=n),n))
            for i,(n,m) in enumerate(zip(B,UNKNOWN,strict=True)):
                for k,forms2 in enumerate(PAIRS):
                    p=[f.format(n=n,m=m) for f in forms2]
                    same=collections.Counter(core.encode_text(p[0]))==collections.Counter(core.encode_text(p[1]))
                    for j,q in enumerate(p):queries.append((f"scope-{k}",f"{i}-{k}",same,q,n if j==0 else m))
                for k,f in enumerate(AMB):queries.append((f"negative-{k}",None,False,f.format(n=n,m=m),None))
            if any(tuple(core.encode_text(q)) in training for _,_,_,q,_ in queries):raise RuntimeError("training/heldout input overlap")
            for cohort,pair_id,same,q,n in queries:
                v=vectors(q);t=_fingerprints(v)
                if any(x in boundaries for x in t[:-1]):j,loc=locate_signed_scope(v,model,guard,boundaries,signed)
                else:j,loc=guarded_crossform(v,model,guard)
                ids=core.encode_text(q);pieces=[core.decode_token(x) for x in ids]
                actual=[i for i,piece in enumerate(pieces) if n is not None and piece.strip()==str(n)]
                r=dict(cohort=cohort,pair_id=pair_id,same_token_bag=same,prompt=q,token_ids=ids,expected_position=actual[0] if len(actual)==1 else None,
                    observed_position=j,local_status=loc["status"],role_receipt=loc,expected_key=n,views={})
                for k,inv in views.items():
                    matches=[x for x in inv.rows if x.role in t]
                    expected="unresolved_role" if n is None else "conflicting" if k=="conflictB" and n==B[0] else "supported" if n in A or n in B and k!="A" and not(k=="retractB" and n==B[0]) else "unobserved"
                    observed=inv.observe_role(v,j,local_status=loc["status"])
                    r["views"][k]=dict(expected=expected,observed=observed["status"],heads=observed["matched_heads"],
                        any_token_supported=bool(matches),exact_selected_role=j==r["expected_position"])
                rows.append(r)
            summary={}
            for view in views:
                summary[view]={}
                for c in sorted({r["cohort"].split("-")[0] for r in rows}):
                    group=[r for r in rows if r["cohort"].split("-")[0]==c]
                    summary[view][c]=dict(total=len(group),status_correct=sum(r["views"][view]["expected"]==r["views"][view]["observed"] for r in group),
                        false_support=sum(r["views"][view]["expected"]!="supported" and r["views"][view]["observed"]=="supported" for r in group),
                        any_token_false_support=sum(r["views"][view]["expected"]!="supported" and r["views"][view]["any_token_supported"] for r in group),
                        wrong_role_support=sum(r["views"][view]["observed"]=="supported" and not r["views"][view]["exact_selected_role"] for r in group))
                pairs=collections.defaultdict(list)
                for r in rows:
                    if r["pair_id"] is not None and r["same_token_bag"]:pairs[r["pair_id"]].append(r["views"][view])
                summary[view]["exact_bag_pairs"]=dict(total=len(pairs),both_status_correct=sum(len(v)==2 and all(r["expected"]==r["observed"] for r in v) for v in pairs.values()),
                    both_support_correct_bag=sum(len(v)==2 and all((r["expected"]=="supported")==r["any_token_supported"] for r in v) for v in pairs.values()))
            return dict(seed=seed,input_only=True,release_permitted=False,source_view_owner="V641 archived actual source receipt metadata; simulated active-view lifecycle",
                        pinned_source_sha=data_sha256(heads),source_roles={k:[r.__dict__ for r in v.rows] for k,v in views.items()},
                        calibration=dict(train_ids=TRAIN,answer_used=False,B_filler_used_for_role_fit=False,heldout_used=False),rows=rows,summary=summary)
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6451,6453])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        r=audit(seed,a.assets);(a.out/f"seed-{seed}.json").write_text(json.dumps(r,indent=2));print(seed,r["summary"],flush=True)
if __name__=="__main__":main()
