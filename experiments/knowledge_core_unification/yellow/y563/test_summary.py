import json
from pathlib import Path
def test_actual_partial_custody():
 a=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert a['seeds']==[28351,28353,28357] and a['committed']==309 and a['speculative']==262 and a['prefix_ticks']==12 and a['selected_exact']==213
 assert a['remap_sham_exact_realized_mass_pairs']==3 and a['remap_sham_exact_duration_pairs']==2
 assert a['arms']['remap']['qualified']==3 and a['arms']['remap']['observed']==a['arms']['remap']['required']==46
 assert a['arms']['remap']['ticks']==13 and max(a['arms']['remap']['errors'])<2e-5
 assert a['arms']['frozen']['qualified']==0 and a['arms']['frozen']['ticks']==192 and a['arms']['frozen']['observed']==31
 assert a['arms']['sham']['qualified']==0 and a['arms']['sham']['observed']==46
 assert all(o['matched_prefix'] and o['matched_challenge_root'] and all(v['old_prefix_exact'] for v in o['arms'].values()) for o in a['owners'])
