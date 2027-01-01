import json,sys
from pathlib import Path
from fractions import Fraction
p=Path(sys.argv[1])
owners=[json.loads((p/f'{s}_audited.json').read_text()) for s in (28351,28353,28357)]
assert all(o['status']=='complete' and o['matched_prefix'] and o['matched_challenge_root'] for o in owners)
assert all(a['old_prefix_exact'] for o in owners for a in o['arms'].values())
labels=('unperturbed','frozen','remap','sham')
summary={k:dict(attempts=3,qualified=sum(o['arms'][k]['status']=='qualified_support_assisted' for o in owners),ticks=sum(o['arms'][k]['ticks'] for o in owners),observed=sum(o['arms'][k]['observed'] for o in owners),required=sum(o['arms'][k]['required'] for o in owners),errors=[o['arms'][k]['error'] for o in owners],exact_spent=[o['arms'][k]['spent'] for o in owners]) for k in labels}
result=dict(seeds=[o['seed'] for o in owners],scope='controlled ATP/ADO laboratory perturbation, support-assisted branch inverse only, no learned g or speech',committed=sum(o['committed'] for o in owners),training=sum(o['training_ticks'] for o in owners),warmup=sum(o['warmup_ticks'] for o in owners),speculative=sum(o['speculative'] for o in owners),prefix_ticks=sum(a['prefix_ticks'] for o in owners for a in o['arms'].values()),selected_exact=sum(a['continuation']['selected_exact'] for o in owners for a in o['arms'].values()),prefix_inverse_checks=sum(a['prefix_inverse_checks'] for o in owners for a in o['arms'].values()),continuation_inverse_checks=sum(a['continuation']['inverse_checks'] for o in owners for a in o['arms'].values()),remap_sham_exact_realized_mass_pairs=sum(Fraction(*o['arms']['remap']['spent'])==Fraction(*o['arms']['sham']['spent']) for o in owners),remap_sham_exact_duration_pairs=sum(o['arms']['remap']['ticks']==o['arms']['sham']['ticks'] for o in owners),arms=summary,owners=owners)
assert result['committed']==result['training']+result['warmup']+sum(a['ticks'] for a in summary.values())
print(json.dumps(result,indent=2))
