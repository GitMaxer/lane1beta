import json
from pathlib import Path
def test_actual_controlled_remap_cohort():
 a=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in a]==[28341,28343,28347]
 assert sum(r['committed'] for r in a)==533 and sum(r['speculative'] for r in a)==513
 s=[v for r in a for v in r['sources']];assert len(s)==6
 assert all(v['unperturbed_matches_prior_exact_raw'] for v in s)
 for m,k in [('unperturbed',13),('remap',23)]:
  assert all(v['arms'][m]['field']=='qualified_support_assisted' and v['arms'][m]['max_error']<2e-5 for v in s)
  assert sum(v['arms'][m]['committed'] for v in s)==k
 assert all(v['arms']['frozen_map']['field']=='refused' and v['arms']['frozen_map']['committed']==64 and v['arms']['frozen_map']['unsafe_zone0_pre_ticks']==64 for v in s)
 assert all(v['arms']['remap_sham']['field']=='refused' and v['arms']['remap_sham']['observed']==v['arms']['remap_sham']['required'] for v in s)
 assert all(v['remap_sham_matched']['same_start'] and v['remap_sham_matched']['same_mass'] for v in s)
 assert sum(v['remap_sham_matched']['same_window'] for v in s)==4
