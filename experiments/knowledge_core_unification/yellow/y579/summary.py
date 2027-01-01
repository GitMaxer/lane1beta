import json,sys
from pathlib import Path
from fractions import Fraction as F
p=Path(sys.argv[1])
owners=[json.loads((p/f'{s}_audited.json').read_text()) for s in (28471,28473,28477)];assert all(o['status']=='complete' and o['sources'][0]['matched_challenge_root'] for o in owners)
labels=('unperturbed','frozen_map','remap','joint_remap','joint_remap_sham');summary={}
for label in labels:
 aa=[o['sources'][0]['arms'][label] for o in owners]
 data=dict(attempts=3,qualified=sum(a['physical_factual_custody'] for a in aa),committed=sum(a['committed'] for a in aa),speculative=sum(a['speculative'] for a in aa),support=sum(a['observed'] for a in aa),required=sum(a['required'] for a in aa),max_errors=[a['max_error'] for a in aa],tonic_units=sum(a['tonic_units'] for a in aa),mass=[a['mass'] for a in aa],unsafe_zone0_pre_ticks=sum(a['unsafe_zone0_pre_ticks'] for a in aa),selected_exact=sum(a['counts']['selected_exact'] if 'counts'in a else a['selected_exact'] for a in aa),inverse_checks=sum(a['counts']['branch_inverse'] if 'counts'in a else a['inverse_checks'] for a in aa))
 if label.startswith('joint'):data['causal_counts']={k:sum(a['causal']['counts'][k] for a in aa) for k in aa[0]['causal']['counts']}
 summary[label]=data
compact=[]
for o in owners:
 s=o['sources'][0];arms={}
 for k,a in s['arms'].items():
  arm={n:a[n] for n in ('committed','speculative','field','max_error','observed','required','mass','tonic_units','unsafe_zone0_pre_ticks','physical_factual_custody')}
  if 'causal' in a:arm['causal_counts']=a['causal']['counts']
  arms[k]=arm
 compact.append(dict(seed=o['seed'],raw_sha=o['raw_sha'],committed=o['committed'],speculative=o['speculative'],prep_weight_equal=o['prep_weight_equal'],matched_challenge_root=s['matched_challenge_root'],remap_joint_matched=s['remap_joint_matched'],joint_sham_matched=s['joint_sham_matched'],arms=arms))
result=dict(scope='fresh controlled zone0 ATP/ADO initial block, actual safe remap and staged current tonic; no spontaneous plasticity or native speech',committed=sum(o['committed'] for o in owners),speculative=sum(o['speculative'] for o in owners),training=60,warmup=24,extra_prep=96,aggregate=summary,owners=compact)
assert result['committed']==60+24+96+sum(a['committed'] for a in summary.values()) and result['speculative']==sum(a['speculative'] for a in summary.values())
print(json.dumps(result,indent=2))
