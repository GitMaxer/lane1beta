import json
from pathlib import Path

def test_fresh_actual_ranking_guard_not_overclaim():
    d=json.loads(Path(__file__).with_name('summary.json').read_text());assert tuple(o['seed'] for o in d['owners'])==(28591,28593,28597)
    assert (d['committed'],d['speculative'],d['physical_computations'])==(470,10,480)
    p=d['policies'];assert p['gibbs']==p['markov']==dict(attempts=3,route_covered=3,qualified_actual=2)
    assert p['original']==dict(attempts=3,route_covered=3,qualified_actual=1) and p['minimum_mass']==dict(attempts=3,route_covered=0,qualified_actual=0)
    assert d['unique_actual_qualified']==2 and all(o['picks']['gibbs']==o['picks']['markov'] for o in d['owners'])
