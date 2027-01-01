import json
from pathlib import Path
def test_actual_scope():
 a=json.loads(Path(__file__).with_name('actual.json').read_text());assert len(a)==3 and sum(r['physical_ticks'] for r in a)==1772 and sum(r['local_valid'] for r in a)==1152 and sum(r['local_unknown'] for r in a)==0
 assert sum(r['actual_stock'] for r in a)==395 and sum(r['hypothetical_reach'] for r in a)==654 and all(r['phase_counts']=={'awake':576} for r in a)
 assert all(r['windows'][k]['neutral_history']['changed_decisions']==0 for r in a for k in ('0','256','512'))
 assert [sum(r['windows'][k]['neutral_history']['current']['tp'] for r in a) for k in ('0','256','512')]==[51,7,10]
