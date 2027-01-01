import json
from pathlib import Path
from fractions import Fraction as F

def test_controlled_current_prediction_and_admission():
    d=json.loads(Path(__file__).with_name('summary.json').read_text());assert tuple(o['seed'] for o in d['owners'])==(28551,28553,28557)
    assert (d['committed'],d['speculative'],d['physical_computations'])==(290,181,471)
    assert d['admission_counts']=={'no_eligible_actual_prior_load':2,'controlled_pre_safe_crossing':1}
    assert (d['actual_crossings'],d['frozen_qualified'],d['predicted_qualified'],d['sham_qualified'],d['actual_rescues'],d['strict_matched_shams'])==(1,0,1,0,1,0)
    o=d['owners'][-1];assert o['actual_pre_safe'] and o['actual_current_unsafe'] and o['max_prediction_error']==0 and o['predicted_ado']==o['actual_ado']>.75
    a=o['arms'];assert a['frozen_stock']['observed']==12 and a['predicted_stock']['observed']==16 and a['frozen_stock']['ticks']==64 and a['predicted_stock']['ticks']==35
    assert F(*a['predicted_stock']['spent'])<=F(*o['global_budget']) and a['predicted_stock']['spent']==a['predicted_sham']['spent'] and not o['strict_matched_sham']
