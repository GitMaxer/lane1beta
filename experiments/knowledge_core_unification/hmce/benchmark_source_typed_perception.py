"""Frozen synthetic source-typing control, current UKC/HMCE witnesses.
Not native spikes, factual recall, or arbitrary text understanding.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
from . import AtlasRouter
from .source_typed_perception import source_signal
from ..global_merge.smoke import BASE,SHARED
sys.path.extend(map(str,(*SHARED,BASE.parent/'hmce'/'typed_atlas',BASE.parent/'hmce'/'ukc_bridge')))
from .test_source_typed_perception import Fixture
SEEDS=(4241,4253,4259,4261)
def run():
 rows=[]
 for seed in SEEDS:
  for law in ('source_property','random_labels'):
   f=Fixture(seed,seed+100,law=='random_labels',24);a=AtlasRouter(f.view,'s','object',tuple(f.examples));out=[]
   for cues,truth in f.held:
    _,sig=source_signal(f.core,'s',cues,'object');typed=f.model.estimate(cues);legacy=a.classify(sig)
    t=dict(typed.profile.categories).get('hub');q=dict(legacy.categories).get('hub')
    out.append(dict(truth=truth,source_estimate=t,target_anchor_estimate=q,source_status=typed.status,relation_status=f.core.query('s',cues,'object').status,authority=typed.authority))
   rows.append(dict(seed=seed,law=law,n=len(out),source_correct=sum(r['source_estimate']is not None and (r['source_estimate']>.5)==bool(r['truth'])for r in out),target_correct=sum(r['target_anchor_estimate']is not None and (r['target_anchor_estimate']>.5)==bool(r['truth'])for r in out),unknown_relations=sum(r['relation_status']=='unknown' for r in out),authority_count=sum(r['authority']for r in out),rows=out))
 return dict(scope='authored 64D source features, supervised typed property with independently registered cue/row witnesses, no native owner',seeds=SEEDS,rows=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();result=run();a.out.write_text(json.dumps(result,indent=2)+'\n');print([(r['seed'],r['law'],r['source_correct'],r['target_correct'],r['n'])for r in result['rows']])
