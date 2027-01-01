import itertools
from fractions import Fraction as F
import pytest
from experiments.knowledge_core_unification.yellow.y526.lazy import lazy_select
def scenario(statuses,masses,tonics):
 subsets=[(0,1),(0,),(1,)];spec=[dict(subset=s,mass=(m,4)) for s,m in zip(subsets,masses)]
 outcomes={s:dict(subset=s,status='qualified' if q else 'refused',cost_branch=(m,4),cost_tonic=t) for s,m,q,t in zip(subsets,masses,statuses,tonics)}
 actual=[x for x in outcomes.values() if x['status']=='qualified'];want=min(actual,key=lambda x:(-len(x['subset']),F(*x['cost_branch']),x['cost_tonic'],x['subset'])) if actual else None
 called=[]
 def preview(s):
  called.append(s['subset']);return outcomes[s['subset']]
 got,receipt=lazy_select(spec,preview);assert got==want and called==receipt['tested'] and len(called)+len(receipt['skipped'])==3
 return called
def test_exhaustive_fixed_cost_upper_bound():
 for st in itertools.product((False,True),repeat=3):
  for a,b in itertools.product((1,2,3),repeat=2):
   for t in itertools.product((0,1,7),repeat=3):
    scenario(st,(a+b,a,b),t)
def test_dominance_stops_expensive_previews():
 assert scenario((True,True,True),(3,1,2),(5,0,0))==[(0,1)]
 assert scenario((False,True,True),(3,1,2),(0,8,0))==[(0,1),(0,)]
 assert scenario((False,True,True),(2,1,1),(0,8,0))==[(0,1),(0,),(1,)]
def test_cost_contract_refuse():
 with pytest.raises(ValueError):lazy_select([dict(subset=(0,),mass=(1,3))],lambda s:dict(subset=(0,),status='qualified',cost_branch=(1,4),cost_tonic=0))

def test_final_archive_exact_selection():
 import json
 from pathlib import Path
 d=json.loads(Path(__file__).with_name('full_summary.json').read_text());assert d['all_attempts']==16 and d['matched_preview_selections']==37 and d['speculative_original']==89 and d['speculative_lazy']==73 and d['terminal_committed_avoidable']==248
