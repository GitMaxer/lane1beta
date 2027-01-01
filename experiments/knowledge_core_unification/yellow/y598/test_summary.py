import json
from pathlib import Path

def test_fresh_locked_propensity():
    d=json.loads(Path(__file__).with_name('summary.json').read_text());assert tuple(o['seed'] for o in d['owners'])==(28571,28573,28577)
    assert d['cal_seal']=='e3a01b7d8603682dae703ba43ed7121f2dc7bf4160237517b472732a6a5d4497'
    assert (d['committed'],d['speculative'])==(6228,0) and d['full_observation_coverage'] and d['strict_fresh_propensity_potential'] and not d['physical_authority'] and not d['production_activation']
    assert d['best_baseline']=='markov' and d['pooled_relative_nll_gain']>=.05 and all(o['gain']>=.05 and o['metrics']['gibbs']['rows']==2048 for o in d['owners'])
    p=d['pooled'];assert p['gibbs']['top1']==4520 and p['markov']['top1']==4229 and p['gibbs']['brier']<p['markov']['brier'] and p['gibbs']['nll']<p['frozen_gibbs']['nll']
    assert all(h['gibbs']['nll']<h['markov']['nll'] for h in d['halves'])
