import json
from pathlib import Path
from fractions import Fraction as F

def test_first_actual_eligible_prior_load_and_rescue():
    d=json.loads(Path(__file__).with_name('summary.json').read_text());assert tuple(o['seed'] for o in d['owners'])==(28561,28563,28567)
    assert (d['committed'],d['speculative'],d['physical_computations'])==(469,517,986)
    assert (d['actual_crossings'],d['frozen_qualified'],d['predicted_qualified'],d['sham_qualified'],d['actual_rescues'],d['strict_matched_shams'])==(3,0,3,0,3,3)
    assert [o['wait_ticks'] for o in d['owners']]==[0,1,1] and [o['arms']['predicted_stock']['ticks'] for o in d['owners']]==[16,7,23]
    for o in d['owners']:
        a=o['arms'];assert o['actual_pre_safe'] and o['actual_current_unsafe'] and o['predicted_ado']==o['actual_ado']>.75 and o['max_prediction_error']<=4e-15
        assert a['frozen_stock']['observed']==12 and a['predicted_stock']['observed']==16 and a['predicted_sham']['status']=='refused' and o['strict_matched_sham']
        assert F(*a['predicted_stock']['spent'])<=F(*o['global_budget']) and a['predicted_stock']['spent']==a['predicted_sham']['spent']
