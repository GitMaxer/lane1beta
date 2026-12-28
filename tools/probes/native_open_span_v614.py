#!/usr/bin/env python3
"""Read-only real BPE/VSA localization of unseen multi-token input spans."""
from __future__ import annotations
import argparse,json,random,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.cognition.language.query_preparation import fit_phase_map
from tools.probes.native_open_role_v611 import TRAIN,FORMS
from tools.probes.deep_research.native_contextual_role import fit_role_anchors,locate_role_crossform,locate_role_span_crossform
VALUES=("twenty nine","one hundred thirteen","eighty two","hydrogen","new isotope","forty seven")
RESERVE=("What symbol is assigned to element {v}?",
         "Atomic number {v}: report its symbol.",
         "State the chemical symbol of element {v}, now.",
         "For element {v}, which symbol is used?")
def audit(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with tempfile.TemporaryDirectory(prefix="v614-open-span-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for n in ("vocab.json","merges.txt"):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
             cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def vectors(prompt):return torch.stack([core.get_vec64(t) for t in core.encode_text(prompt)]).numpy()
            forms=[[vectors(f.format(n=n)) for n in TRAIN] for f in FORMS]
            phase=fit_phase_map(core,[FORMS[0].format(n=n) for n in TRAIN])
            slot=int(torch.nonzero(phase["rms"]>0)[0]);model=fit_role_anchors(forms,slot)
            rows=[]
            for v in VALUES:
                for i,f in enumerate(RESERVE):
                    prompt=f.format(v=v);ids=core.encode_text(prompt);val=core.encode_text(v)
                    starts=[j for j in range(len(ids)-len(val)+1) if ids[j:j+len(val)]==val]
                    expected=(starts[0],starts[0]+len(val)) if len(starts)==1 else None
                    observed,receipt=locate_role_span_crossform(vectors(prompt),model)
                    atom,ainfo=locate_role_crossform(vectors(prompt),model)
                    rows.append(dict(kind=f"new-{i}",prompt=prompt,value=v,token_count=len(val),expected=expected,
                                     observed=observed,receipt=receipt,atomic_position=atom,atomic_receipt=ainfo))
                neg=f"What symbol is assigned to element {v}? What symbol is assigned to element twenty nine?"
                obs,rec=locate_role_span_crossform(vectors(neg),model)
                rows.append(dict(kind="two-roles",prompt=neg,expected=None,observed=obs,receipt=rec))
                neg=f"The words {v} are used in a sentence."
                obs,rec=locate_role_span_crossform(vectors(neg),model)
                rows.append(dict(kind="unrelated",prompt=neg,expected=None,observed=obs,receipt=rec))
            return dict(seed=seed,input_only=True,rows=rows,summary={kind:dict(correct=sum(r["observed"]==r["expected"] for r in rows if r["kind"]==kind),
                               declined=sum(r["observed"] is None for r in rows if r["kind"]==kind),count=sum(r["kind"]==kind for r in rows))
                            for kind in sorted({r["kind"] for r in rows})},release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6141,6143])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        r=audit(seed,a.assets);(a.out/f"seed-{seed}.json").write_text(json.dumps(r,indent=2)+"\n");print(seed,r["summary"],flush=True)
if __name__=="__main__":main()
