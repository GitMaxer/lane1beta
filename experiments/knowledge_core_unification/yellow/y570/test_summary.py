import json
from pathlib import Path
from fractions import Fraction
def test_actual_feedback_impulse():
 a=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert a['committed']==228 and a['speculative']==0 and a['all_attempts']==a['arms_complete']==9 and a['paired_ticks']==96
 h,f=a['aggregate']['half'],a['aggregate']['full']
 assert h['paired_ticks']==f['paired_ticks']==48
 for x in (h,f):
  assert x['spike_difference_total']==x['mesh_winner_difference_total']==0
  assert x['last_tick_nonzero_mesh']==3 and x['first_tick_nonzero_mesh']==0
  for k in ('ca','branch_v','plateau'):assert x['compartment'][k]['maximum']==0
  for k in ('v_a','v_d','v_s','energy'):assert all(v>0 for v in x['compartment'][k]['last'])
  assert x['compartment']['v_a']['first_local_only']
 assert all(Fraction(*v)==2*Fraction(*u) for u,v in zip(h['suppressed_l1'],f['suppressed_l1']))
 assert all(v>u for u,v in zip(h['compartment']['v_a']['first'],f['compartment']['v_a']['first']))
 assert all(v>u for u,v in zip(h['compartment']['v_s']['first'],f['compartment']['v_s']['first']))
