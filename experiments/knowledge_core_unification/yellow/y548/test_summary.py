import json
from pathlib import Path
from fractions import Fraction as F
def test_actual_bounds():
 r=[z for d in json.loads(Path(__file__).with_name('actual.json').read_text()) for s in d['sources'] for z in s['zones']]
 assert len(r)==32 and sum(z['old_splits'] for z in r)==11 and sum(z['splits'] for z in r)==1
 assert sum(len(z['old_bins']) for z in r)==sum(len(z['bins']) for z in r)==43
 assert all(F(*z['bound'])<=F(*z['old_bound']) for z in r)
 assert sum(z['reason']=='noninferior_whole_facet' for z in r)==10
