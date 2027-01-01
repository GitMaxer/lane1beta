import json
from pathlib import Path
def test_actual_native_summary():
 a=json.loads(Path(__file__).with_name('actual.json').read_text());s=a['summary'];assert a['physical_ticks']==820 and a['independent_teaching_ticks']==20 and a['native_inverses']==106 and a['max_inverse_delta']==0
 assert s['full']['planned_positive']==136 and s['simplex']['planned_positive']==88 and s['full']['planned_batches']==32 and s['simplex']['planned_batches']==27
 assert s['full']['correct']['qualified']==10 and s['simplex']['correct']['qualified']==11 and s['full']['sham']['qualified']==s['simplex']['sham']['qualified']==0
 assert all(s[x]['strict_contrasting_correct']==10 and s[x]['strict_window_pairs']==11 for x in s)
 assert s['simplex']['correct']['physical_ticks']==152 and s['full']['correct']['physical_ticks']==208 and all(s[x][m]['false_predicted']==0 for x in s for m in ('correct','sham'))
