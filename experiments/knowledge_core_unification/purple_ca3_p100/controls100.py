"""Actual P89 cleanup negative controls: add rows alone, unordered bag scope,
role-only scope, fully ordered+role scope. Each uses actual identical q/SDR and
native score. Highest candidate among observed clauses is diagnostic, not a
claim that the counterfactual Flat rerouting would have identical clause count.
"""
from collections import Counter
import json,sys
from pathlib import Path
import torch
from audit100 import make,ledger,need,tensor
from scope_completion import observed_scope,Bank
from ziwago.cognition.language.parts.readout_math import ReadoutMath
def run(root):
    _,_,cand,_,_,_,_=make(root)
    root=Path(root);cases=json.load(open(root/'free.json'))['rows']
    raws={r['case']:r['actual']for r in ledger(root/'postA.native.jsonl.gz')if r['stage']=='native_free'}
    counters={m:Counter() for m in ['unrestricted','role_only','unordered_source_role','ordered_source_role']}
    pair_out={m:{} for m in counters}
    for i,r in enumerate(cases):
        k=observed_scope(cand.owner,r['prompt'])
        if k not in cand.map:continue
        want=cand.map[k];actual=raws[r['case']]
        clean=[x for x in actual['physical_source_events']if x['stage']=='ca3_cleanup']
        for mode,ct in counters.items():
            idx=[]
            for sk,row in cand.map.items():
                ok=(mode=='unrestricted' or
                    mode=='role_only'and k.role==sk.role or
                    mode=='unordered_source_role'and (k.role,k.action,k.relation,{k.left,k.right})==(sk.role,sk.action,sk.relation,{sk.left,sk.right}) or
                    mode=='ordered_source_role'and k==sk)
                if ok:idx.append(row)
            choices=[]
            for j,e in enumerate(clean):
                sub=Bank(cand.bank,idx)
                p,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(sub,tensor(e['q']),tensor(e['sdr'])if e['sdr']is not None else None)
                row=idx[sub.last_top_pole_idx]if poles else None
                if j==0:
                    ct['first_calls']+=1
                    ct['first_correct_at_025']+=bool(poles and poles[0][0]>=.25 and row==want)
                if poles and poles[0][0]>=.25:choices.append((float(poles[0][0]),j,row,p))
                ct['all_calls']+=1
                ct['all_correct_at_025']+=bool(poles and poles[0][0]>=.25 and row==want)
            choices.sort(key=lambda x:x[0],reverse=True)
            selected=[]
            for x in choices:
                if not any(float(x[3]@y[3])>.88 for y in selected):selected.append(x)
                if len(selected)>=2:break
            ct['known_queries']+=1;ct['best_clause_correct']+=bool(choices and choices[0][2]==want)
            ct['all_selected_correct']+=bool(selected and all(x[2]==want for x in selected))
            pair_out[mode][i]=[x[2]for x in selected]
    # Compare corresponding 3 templates x 3 roles x 2 endpoint pair groups.
    for mode,ct in counters.items():
        for i in list(range(9))+list(range(18,27)):
            ct['reverse_pairs']+=1
            ct['reverse_selected_row_lists_distinct']+=pair_out[mode][i]!=pair_out[mode][i+9]
    return {k:dict(v)for k,v in counters.items()}
if __name__=='__main__':
    r=run(Path(sys.argv[1]));Path(sys.argv[2]).write_text(json.dumps(r,sort_keys=True,indent=2)+'\n');print(r)
