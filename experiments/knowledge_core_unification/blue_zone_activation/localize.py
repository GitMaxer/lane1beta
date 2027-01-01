"""Audit actual ordered CA3 clause pair transport, not first clause alone.
The comma in held paraphrases creates two real native clauses. No hidden
claim of final selected pole count/order beyond these instrumented calls."""
import argparse,ast,json,lzma
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from .benchmark import OBJECTS,RELATIONS,CONTEXTS
from .summarize import load
def run(d):
    a,b,c=[d['source'][k] for k in ('labels_a','labels_b','labels_c')]
    out={}
    for mode,ar in d['arms'].items():
        out[mode]={}
        for st,v in ar['stages'].items():
            if 'evaluation' not in v:continue
            groups=defaultdict(list)
            for x in v['eval_transport']:groups[x['prompt']].append(x)
            h={k:defaultdict(set)for k in ('raw','presented','ca3')};counts=Counter();acc=Counter();route_changes=0
            for x in v['evaluation']['rows']:
                o,r,j=ast.literal_eval(x['case_id'].split('-',2)[2])
                y=(a[o]+c[j])%3 if j==0 else (b[r]+c[j])%3 if j==1 else (a[o]*b[r]+c[j])%3 if j==2 else (a[o]+b[r]+c[j])%3
                p=f'In {CONTEXTS[j]}, report the badge for {OBJECTS[o]} performing {RELATIONS[r]}.'
                rec=groups[p];counts[len(rec)]+=1
                if len(rec)!=2:continue
                for field in h:h[field][tuple(z[field]for z in rec)].add(y)
                pred=int(np.array(rec[0]['resonance']).sum(0).argmax());acc['n']+=1
                acc['source_correct']+=int(pred==y);acc['both']+=int(pred==y and x['completed_correct'])
                acc['source_correct_native_wrong']+=int(pred==y and not x['completed_correct'])
                acc['source_wrong_native_correct']+=int(pred!=y and x['completed_correct'])
                route_changes+=int(tuple(rec[0]['pages'])!=tuple(rec[1]['pages']))
            out[mode][st]=dict(clause_counts=dict(counts),pairs={k:dict(unique=len(v),mixed_label=sum(len(x)>1 for x in v.values()))for k,v in h.items()},source_native=dict(acc),within_case_route_changes=route_changes)
    return dict(seed=d['seed'],arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=dict(primary=[run(load(f))for f in sorted(a.dir.glob('native_*.json.xz'))],chemical=[run(load(f))for f in sorted(a.dir.glob('chem_*.json.xz'))])
    a.out.write_text(json.dumps(res,indent=2))
