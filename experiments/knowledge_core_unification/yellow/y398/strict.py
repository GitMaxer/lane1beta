"""Apply Wave20's strict per-cell replay to independently pinned Y398/Y400 owner cohort."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from ..y397 import verify as v
from .run import SEEDS

def main():
 p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 _,t,c,prefix=v.STAGES['y395'];v.STAGES['y395']=(SEEDS,t,c,prefix)
 man=json.loads(a.manifest.read_text());r=[]
 for f in a.paths:
    doc,sha=v.pinned(f,man,'y395');r.append(v.verify(doc,'y395',sha,replay_local=True))
 if {x['seed'] for x in r}!=set(SEEDS) or len(r)!=len(SEEDS):raise ValueError('incomplete independent seed cohort')
 a.out.write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
