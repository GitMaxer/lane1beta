import json
from pathlib import Path
P=Path(__file__).parent
def test_archive():
 r=[z for d in json.loads((P/'actual.json').read_text()) for s in d['sources'] for z in s['zones']]
 assert len(r)==32 and sum(x['old_splits'] for x in r)==11 and sum(x['new_splits'] for x in r)==0
 assert sum(x['old_batches'] for x in r)==43 and sum(x['new_batches'] for x in r)==44
