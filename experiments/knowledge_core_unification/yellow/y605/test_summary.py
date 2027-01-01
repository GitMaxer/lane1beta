import json
from pathlib import Path
def test_prospective_event_gate():
 x=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in x['owners']]==[28611,28613,28617]
 assert x['committed']==6228 and x['speculative']==0
 assert all(r['committed']==2076 and r['observation_stop']=='horizon_no_eligible_crossing' and r['gain']>=.05 for r in x['owners'])
 best=x['best_baseline']; p=x['pooled']; a=p['logistic']; b=p[best]
 assert a['rows']==b['rows']==6144 and a['nonempty_actual']==b['nonempty_actual']==2200
 assert abs(x['pooled_gain']-(1-a['nll']/b['nll']))<1e-12
 assert a['brier']<=b['brier'] and a['nll']<p['frozen_logistic']['nll']
 assert all(h['logistic']['nll']<min(h[k]['nll'] for k in ('uniform_beta','markov_beta','gibbs_beta','gibbs_past_beta','frozen_logistic')) for h in x['halves'])
 assert x['strict_fresh_event_potential'] and not x['physical_authority'] and not x['production_activation']
