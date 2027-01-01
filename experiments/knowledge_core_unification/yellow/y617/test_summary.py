import json
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y617.receipt import ArchiveCanonical
def test_archived_canonical_contract():
 x=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in x['owners']]==[28561,28563,28567]
 assert x['actual_positive_coordinates']==48 and x['structural_zeros_declared']==720
 assert x['qualified_archived_fields']==3 and x['all_refusal_checks']==21
 assert x['max_error']<1e-4 and x['committed']==x['speculative']==0
 assert all(all(r['tests'].values()) and r['receipt']['status']=='archived_canonical_numeric_only' and 'values' not in r['receipt'] for r in x['owners'])
 assert not x['current_authority'] and not x['physical_authority'] and not x['production_activation']
