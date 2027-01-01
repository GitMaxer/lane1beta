import json
from pathlib import Path
P=Path(__file__).parent
def test_prospective_result():
 a=json.loads((P/'seal_metadata.json').read_text());h=json.loads((P/'held_summary.json').read_text())
 assert len(a['fit_all'])==len(a['cal_all'])==2 and all(x['status']=='complete' for x in a['fit_all']+a['cal_all'])
 assert sum(x['physical_ticks'] for x in a['fit_all']+a['cal_all'])==758 and sum(x['preview_ticks'] for x in a['fit_all']+a['cal_all'])==404
 assert h['total_committed']==1517 and h['total_speculative']==234
 assert all(v['qualified']==16 for v in h['modes'].values())
 assert h['modes']['always']['route']==43 and h['modes']['always']['speculative']==49
 assert h['modes']['history']['route']==48 and h['modes']['history']['speculative']==44
 assert h['modes']['adaptive']['learned_state_changes']==40
 assert all(v['matched_total_computations']>=92 for v in h['modes'].values())
 assert 'models' not in a and 'fit_models' not in a
