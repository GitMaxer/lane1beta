import json
from pathlib import Path
from fractions import Fraction as F
P=Path(__file__).parent
def test_archive():
 a=[x for d in json.loads((P/'actual.json').read_text()) for x in d['sources']]
 assert len(a)==16
 v=[F(*x['precision_noninferior']['reciprocal'])/F(*x['baseline']['reciprocal']) for x in a]
 assert sum(t<1 for t in v)==7
 assert min(v)<F(74,100) and max(v)==1
 assert all(x['baseline']['batches']==x['precision_noninferior']['batches'] for x in a)
