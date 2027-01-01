import json
from pathlib import Path
def test_conditional_cost():
 r=json.loads(Path(__file__).with_name('actual.json').read_text())
 assert len(r[0]['pairs'])==4 and all(x['same_window'] for x in r[0]['pairs'])
 assert sum(x['same_mass'] for x in r[0]['pairs'])==2
 a=[x for d in r[1:] for x in d['pairs']]
 assert len(a)==8 and all(x['same_mass'] and not x['same_window'] and x['active']['ticks']<x['stock']['ticks'] for x in a)
 assert all(sum(x['active']['load_sum'])<sum(x['stock']['load_sum']) for x in a)
 assert sum(sum(x['prefix_active']['load_sum'])>sum(x['prefix_stock']['load_sum']) for x in a)==4
