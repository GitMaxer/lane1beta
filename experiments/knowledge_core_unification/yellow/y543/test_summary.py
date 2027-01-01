import json
from pathlib import Path
P=Path(__file__).parent
def test_archive():
 r=[x for s in (28223,28227) for x in json.loads((P/f'{s}.bound.json').read_text())['arms']]
 assert sum(x['baseline_first']+x['baseline_second'] for x in r)==143
 assert sum(x['bounded_first']+x['bounded_second'] for x in r)==113
 assert sum(x['exact_selections'] for x in r)==23
