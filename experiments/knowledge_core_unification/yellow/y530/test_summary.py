import json
from pathlib import Path
P=Path(__file__).parent
def test_repeat_status():
 r=json.loads((P/'actual.json').read_text())
 assert [x['seed'] for x in r]==[28161,28163,28167]
 assert sum(x['physical_ticks'] for x in r)==2708
 assert sum(x['score_rows'] for x in r)==259
 assert r[1]['rounds'][-1]['fit_complete']==12 and r[1]['controls']['all_span_null']['max_drift']>2e-6 and r[1]['held']=={}
 assert r[2]['rounds'][-1]['norm']==0 and r[2]['held']=={}
 assert r[0]['held']['robust']['complete']==12 and all(r[0]['held'][k]['complete']==10 for k in ('baseline','duration0_null','all_span_null'))
