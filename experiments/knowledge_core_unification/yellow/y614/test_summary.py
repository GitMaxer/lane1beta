import json
from pathlib import Path
def test_actual_conditional_negative():
 x=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in x['owners']]==[28641,28643,28647]
 assert x['cal_candidate_rows']==96 and x['cal_active_rows']==48 and x['cal_success_rows']==36
 assert x['committed']==x['speculative']==0
 assert x['best_control']=='beta' and x['pooled_gain']<0
 assert x['pooled']['markov']['top_qualified']==18
 assert not x['strict_cal_gate'] and not x['physical_authority'] and not x['production_activation']
