import json
from pathlib import Path

def test_fresh_varied_context_transfer_and_incremental_negative():
    d=json.loads(Path(__file__).with_name('summary.json').read_text());assert tuple(o['seed'] for o in d['owners'])==(28601,28603,28607)
    assert d['full_coverage'] and (d['committed'],d['speculative'])==(6228,0) and not d['physical_authority']
    assert d['qualification']['gibbs']['strict_contextual_potential'] and d['qualification']['gibbs']['pooled_gain']>.08
    assert not d['qualification']['context']['strict_contextual_potential'] and d['qualification']['context']['pooled_gain']<0
    assert d['pooled']['gibbs']['top1']==4558 and d['pooled']['context']['top1']==4581 and d['pooled']['markov']['top1']==4548
