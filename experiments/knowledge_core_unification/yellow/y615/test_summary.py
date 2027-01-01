import json
from pathlib import Path
def test_archived_bounded_alternatives_and_feedback():
 x=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in x['owners']]==[28641,28643,28647]
 assert x['oracle']==23 and x['committed']==x['speculative']==0
 assert [(x['pooled'][k]['k1']['qualified'],x['pooled'][k]['k2']['qualified']) for k in ('event','route','markov')]==[(14,19),(16,21),(18,21)]
 assert all(v['strict_archive_gate'] and v['both_success_extra_mass']==v['both_success_extra_tonic']==0 for v in x['pooled'].values())
 assert x['beta_learning']['adaptive']['qualified']==x['beta_learning']['frozen']['qualified']==16
 assert all(o['adaptive_different_nominations']==0 for o in x['owners'])
 assert not x['beta_strict_archive_gate'] and not x['physical_authority'] and not x['production_activation']
