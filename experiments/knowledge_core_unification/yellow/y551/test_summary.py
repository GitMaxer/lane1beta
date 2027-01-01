import json
from pathlib import Path
def test_actual():
 a=[x for d in json.loads(Path(__file__).with_name('actual.json').read_text()) for x in d['arms']]
 assert sum(x['ticks'] for x in a)==65
 assert sum(x['original_actual_previews'] for x in a)==121 and sum(x['prior_previews'] for x in a)==88
 assert sum(x['actual_deferred_refused'] for x in a)==33 and sum(x['actual_deferred_qualified'] for x in a)==0 and sum(x['selected_changed'] for x in a)==0
