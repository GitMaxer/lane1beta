"""M69 stricter novel source families, separate from official SICK split.
No text or weights published, non-commercial research.
"""
from pathlib import Path
import argparse,json
from .sick_component_split import split
from .benchmark_sick_semantic_prior import run
from .sick_semantic_prior import SICK_SHA
from .benchmark_scope_operator import Native
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--sick',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();rows=[]
    for seed in (69101,69111):
        data,info=split(a.sick,seed);n=Native(a.assets,seed);r=run(data,n,seed,None);r['split']=info
        for arm in r['result'].values():arm['metrics']['component_test']=arm['metrics'].pop('official_test')
        rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='SICK noncommercial relatedness source family connected-component split, original/generated disjoint, not official benchmark',source='https://aclanthology.org/L14-1314/',source_sha=SICK_SHA,license='CC BY-NC-SA 3.0',panels=rows),indent=2,sort_keys=True)+'\n')
