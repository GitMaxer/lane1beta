#!/usr/bin/env python3
"""Actual BPE/VSA sensory cue link-layer diagnostic, not native stream learning."""
from __future__ import annotations
import argparse,collections,hashlib,itertools,json,random,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from tools.probes.deep_research.native_observable_episode_links import VisibleEvent,match_links

ORDER=tuple(itertools.permutations(range(4)))
TRUTH={(0,1):1,(2,3):-1}
OPPOSITE={(0,3):1,(2,1):-1}
# Observed role fields are controlled diagnostic inputs, not inferred parsing.
# The same noun recurs, and sign can remain correct after wrong linkage.
FIELDS=(("description","flag","red","garden"),("fact","flag","red","garden"),
        ("description","flag","blue","office"),("fact","flag","red","office"))

def score(result,order,truth):
    accepted=result["links"];correct=0;sign_correct=0;both=0;wrong_sign=0
    true_desc={a:sgn for (a,_),sgn in truth.items()}
    for r in accepted:
        a,b=order[r["description"]],order[r["fact"]]
        match=(a,b) in truth
        sign=r["sign"]==true_desc[a]
        correct+=match;sign_correct+=sign;both+=match and sign;wrong_sign+=not sign
    return dict(accepted=len(accepted),lineage_correct=correct,sign_correct=sign_correct,both_correct=both,
                wrong_lineage=len(accepted)-correct,wrong_sign=wrong_sign,expected=len(truth))

def audit(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="v640-visible-link-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for f in ("vocab.json","merges.txt"):shutil.copyfile(assets/f,target/f)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            visible={}
            def fingerprint(s):
                if s is None:return None
                if s not in visible:
                    ids=core.encode_text(" "+s)
                    v=torch.stack([core.get_vec64(t) for t in ids]).numpy()
                    visible[s]=dict(ids=ids,fingerprint=hashlib.sha256(np.asarray(v,dtype="<f4").tobytes()).hexdigest())
                return visible[s]["fingerprint"]
            def make(condition):
                fields=[list(q) for q in FIELDS]
                if condition=="cue_swap":fields[1][3],fields[3][3]=fields[3][3],fields[1][3]
                if condition=="cue_free":
                    for row in fields:row[3]=None
                if condition=="cue_collision":
                    for row in fields:row[3]="garden"
                return [VisibleEvent(k,fingerprint(n),fingerprint(c),fingerprint(q)) for k,n,c,q in fields]
            rows=[]
            for condition in ("observable","cue_swap","cue_free","cue_collision"):
                ev=make(condition)
                for order in ORDER:
                    for mode in ("window","cue_guard"):
                        observed=[ev[i] for i in order]
                        result=match_links(observed,mode=mode,window=8,capacity=8)
                        s=score(result,order,TRUTH)
                        row=dict(condition=condition,mode=mode,order=order,result=result,score=s,
                            observed_input=[dict(kind=e.kind,noun=e.noun,colour=e.colour,cue=e.cue) for e in observed])
                        if condition=="cue_free":
                            # Exactly same learner actions, opposite latent history.
                            row["counterfactual_latent_score"]=score(result,order,OPPOSITE)
                        rows.append(row)
            totals={}
            for condition in ("observable","cue_swap","cue_free","cue_collision"):
                for mode in ("window","cue_guard"):
                    r=[x["score"] for x in rows if x["condition"]==condition and x["mode"]==mode]
                    totals[condition+":"+mode]={k:sum(v[k] for v in r) for k in r[0]}
            return dict(seed=seed,input_layer_only=True,release_permitted=False,
                        input_scope="actual BPE/VSA fingerprints of explicitly supplied observable fields; no end-to-end parsing or teacher write",
                        fields=FIELDS,truth=sorted((a,b,s) for (a,b),s in TRUTH.items()),
                        opposite=sorted((a,b,s) for (a,b),s in OPPOSITE.items()),fingerprints=visible,
                        rows=rows,summary=totals)
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6319,6321])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        d=audit(seed,a.assets);(a.out/f"seed-{seed}.json").write_text(json.dumps(d,indent=2));print(seed,d["summary"],flush=True)
if __name__=="__main__":main()
