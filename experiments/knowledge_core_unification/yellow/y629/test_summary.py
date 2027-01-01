import json
from pathlib import Path

def test_both_strict_attempts_retained():
    p=Path(__file__).parent
    a,b=(json.loads((p/f).read_text()) for f in ('28693.engineering.audit.json','28693_retry.scope_refusal.audit.json'))
    assert a['raw_sha']!=b['raw_sha'] and a['seed']==b['seed']==28693
    assert a['engineering_partial_only'] and b['scope_refusal_only']
    assert sum(x['physical_ticks'] for x in (a,b))==336 and sum(x['preview_ticks'] for x in (a,b))==18
    assert all(x['current_source_attempts']==0 and x['held_attempts']==0 and not x['physical_authority'] for x in (a,b))
