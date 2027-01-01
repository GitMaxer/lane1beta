import json
from pathlib import Path

def test_fixed_cohort_attempts_and_explicit_noops():
    x=json.loads(Path(__file__).with_name('summary.json').read_text())
    assert x['fixed_owners']==[28781,28783,28787]
    assert x['attempted_owners']==x['completed_pairs']==x['stock_complete']==x['adaptive_complete']==x['exact_noop']==3
    assert x['actual_trigger_opportunities']==x['strict_benefit']==x['completion_regressions']==0
    assert not x['qualified_fresh_cohort'] and not x['physical_authority'] and not x['production_activation']
    assert x['actual_physical_ticks']==102 and x['speculative_ticks']==36 and x['journal_exact_rows']==54
    assert x['common_actual_exact_rows']==x['stock_actual_parity']==x['adaptive_prefix_actual_parity']==9
    assert x['stock_observed']==x['adaptive_observed']==45 and x['stock_route_ticks']==x['adaptive_route_ticks']==9
    assert x['stock_branch_q22']==x['adaptive_branch_q22']==11324621 and x['adaptive_tonic_q8']==0
