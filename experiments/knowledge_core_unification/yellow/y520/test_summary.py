import json
from pathlib import Path
def test_actual_preview_scope():
 a=json.loads(Path(__file__).with_name('actual.json').read_text());assert len(a)==3 and sum(r['committed_ticks'] for r in a)==68 and sum(r['preview_ticks'] for r in a)==24
 assert sum(r['exact_owner_rollbacks'] for r in a)==sum(r['exact_current_observations'] for r in a)==24
 assert sum(r['local_comparator_rows'] for r in a)==48 and sum(r['stock_events'] for r in a)==17 and sum(r['hypothetical_reachable'] for r in a)==5
