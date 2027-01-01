import json
from pathlib import Path
def test_independent_held():
 x=json.loads(Path(__file__).with_name('actual.json').read_text())
 assert x['physical_ticks']==1016 and x['score_rows']==102
 a,b=x['attempts'];assert a['offset']==1 and not a['admitted'] and a['raw_max_drift']>2e-6
 assert b['offset']==2 and b['admitted'] and b['raw_max_drift']<=2e-6 and b['argmax_invariant']
 assert x['control_seal']['fit_only'] and x['control_seal']['held_candidates_not_tuned']
 assert x['held']['robust']['complete']==12 and x['held']['robust']['phases']['B']['complete']==6
 assert all(v['matched_initial']==12 and v['phases']['A']['complete']==6 for v in x['held'].values())
 assert all(x['held'][k]['complete']==10 and x['held'][k]['phases']['B']['complete']==4 for k in ('baseline','duration0_null','repaired_all_span_null'))
 assert sum(v['natural_eos'] for v in x['held'].values())==42
