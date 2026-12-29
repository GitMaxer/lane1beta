#!/usr/bin/env python3
"""Actual BPE/VSA variable-length country-role spans and source support."""
from __future__ import annotations
import argparse,collections,json,random,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.native_contextual_role import _fingerprints
from tools.probes.deep_research.native_role_context_guard import fit_context_guard
from tools.probes.deep_research.native_variable_role_span import fit_variable_span,locate_variable_span,SpanSource,support_span

SOURCE="https://unstats.un.org/unsd/methodology/m49/overview"
A=("France","Germany","Japan","Brazil","New Zealand","South Africa")
B=("United States of America","Bosnia and Herzegovina","Trinidad and Tobago","Dominican Republic","Costa Rica","United Arab Emirates")
U=("Australia","Saudi Arabia","North Macedonia","Sri Lanka","Sierra Leone","Burkina Faso")
FORMS=("What is the ISO code for country {name}?","For country {name}, give its ISO code.","State the ISO code for country {name}.")
NEG=("What is the population of country {name}?","For country {name}, describe the geography.","State the capital of country {name}.")
HELD=("Which ISO code identifies country {name}?","Please give the ISO code for country {name}.","For country {name}, what is its ISO code?")
def audit(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="v653-variable-span-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for f in ("vocab.json","merges.txt"):shutil.copyfile(assets/f,target/f)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def vectors(p):return torch.stack([core.get_vec64(t) for t in core.encode_text(p)]).numpy()
            forms=[[vectors(f.format(name=n)) for n in A] for f in FORMS]
            model=fit_variable_span(forms,max_span=8)
            guard=fit_context_guard([v for group in forms for v in group],[vectors(f.format(name=n)) for f in NEG for n in A])
            def source(name):
                v=vectors(FORMS[0].format(name=name));span,receipt=locate_variable_span(v,model,guard)
                if span is None:raise RuntimeError("unqualified actual source role span")
                return SpanSource(name,_fingerprints(v)[span[0]:span[1]],data_sha256((SOURCE,"observed-name",name)))
            observedA=[source(n) for n in A];observedB=[source(n) for n in B]
            if len({r.role for r in observedA+observedB})!=len(A)+len(B):raise ValueError("unexpected source span alias")
            views={"A":observedA,"AB":observedA+observedB,"retract":observedA+observedB[1:],
                   "conflict":observedA+observedB+[SpanSource("controlled-alias",observedB[0].role,"f"*64)]}
            train={tuple(core.encode_text(f.format(name=n))) for f in FORMS+NEG for n in A}
            rows=[]
            def exact_expected(ids,name):
                # Audit only: no source labels or text offsets in locator.
                needle=tuple(core.encode_text(" "+name))
                hits=[(i,i+len(needle)) for i in range(len(ids)-len(needle)+1) if tuple(ids[i:i+len(needle)])==needle]
                if len(hits)!=1:raise RuntimeError("unqualified actual BPE expected span")
                return hits[0]
            queries=[]
            for cohort,values in (("A",A),("B",B),("U",U)):
                for n in values:
                    for j,f in enumerate(HELD):queries.append((cohort,f.format(name=n),n,None))
            for i,n in enumerate(B):
                rev=" ".join(reversed(n.split()));q=HELD[0].format(name=n);r=HELD[0].format(name=rev)
                queries.extend((("bag_known",q,n,str(i)),("bag_reordered",r,rev,str(i))))
                queries.extend((("two_roles",q+" "+HELD[0].format(name=U[i]),None,None),("unrelated",NEG[0].format(name=n),None,None)))
            for cohort,q,name,pair in queries:
                ids=core.encode_text(q);v=vectors(q);t=_fingerprints(v)
                if tuple(ids) in train:raise RuntimeError("training/held overlap")
                span,receipt=locate_variable_span(v,model,guard)
                expected=None if name is None else exact_expected(ids,name)
                r=dict(cohort=cohort,pair_id=pair,prompt=q,token_ids=ids,expected_span=expected,span=span,receipt=receipt,views={})
                for k,active in views.items():
                    x=support_span(v,span,receipt["status"],active)
                    if name is None:want="unresolved_role"
                    elif k=="conflict" and name==B[0]:want="conflicting"
                    elif name in A or name in B and k!="A" and not(k=="retract" and name==B[0]):want="supported"
                    else:want="unobserved"
                    bag=bool(span is not None and any(collections.Counter(t[span[0]:span[1]])==collections.Counter(y.role) for y in active))
                    r["views"][k]=dict(expected=want,observed=x["status"],heads=x["matched_heads"],bag_supported=bag)
                rows.append(r)
            summary={}
            for view in views:
                summary[view]={}
                for c in sorted({r["cohort"] for r in rows}):
                    g=[r for r in rows if r["cohort"]==c]
                    summary[view][c]=dict(total=len(g),span_correct=sum(r["span"]==r["expected_span"] for r in g),
                        source_correct=sum(r["views"][view]["expected"]==r["views"][view]["observed"] for r in g),
                        false_support=sum(r["views"][view]["expected"]!="supported" and r["views"][view]["observed"]=="supported" for r in g),
                        bag_false_support=sum(r["views"][view]["expected"]!="supported" and r["views"][view]["bag_supported"] for r in g))
                pairs=collections.defaultdict(list)
                for r in rows:
                    if r["pair_id"] is not None:pairs[r["pair_id"]].append(r)
                matched=[x for x in pairs.values() if len(x)==2 and collections.Counter(x[0]["token_ids"])==collections.Counter(x[1]["token_ids"])]
                summary[view]["exact_bag_pairs"]=dict(total=len(matched),both_source_correct=sum(all(r["views"][view]["expected"]==r["views"][view]["observed"] for r in v) for v in matched),
                    bag_both_correct=sum(all((r["views"][view]["expected"]=="supported")==r["views"][view]["bag_supported"] for r in v) for v in matched))
            return dict(seed=seed,input_only=True,release_permitted=False,source_url=SOURCE,source_view="controlled metadata, not actual native observation",
                        calibration=dict(forms=FORMS,train_values=A,answer_used=False,B_filler_used=False,heldout_used=False,model=str(model),guard=str(guard)),
                        views={k:[r.__dict__ for r in v] for k,v in views.items()},rows=rows,summary=summary)
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6531,6533])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        r=audit(seed,a.assets);(a.out/f"seed-{seed}.json").write_text(json.dumps(r,indent=2));print(seed,r["summary"],flush=True)
if __name__=="__main__":main()
