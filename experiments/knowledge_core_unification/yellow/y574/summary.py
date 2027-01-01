import json,collections,sys
from fractions import Fraction as F
from pathlib import Path
p=Path(sys.argv[1])
owners=[json.loads((p/f'{s}_audited.json').read_text()) for s in (28451,28453,28457)]
assert all(o['status']=='complete' and len(o['sources'])==1 for o in owners)
labels=('joint_stock','joint_adaptive','joint_sham');summary={}
for label in labels:
 aa=[o['sources'][0]['arms'][label] for o in owners];pairs=[r for a in aa for r in a['local_pairs']];matched=[r for r in pairs if r.get('match',{}).get('matched')]
 summary[label]=dict(attempts=3,qualified=sum(a['field']=='qualified_support_assisted' for a in aa),committed=sum(a['committed'] for a in aa),speculative=sum(a['speculative'] for a in aa),support=sum(a['observed'] for a in aa),required=sum(a['required'] for a in aa),max_errors=[a['max_error'] for a in aa],tonic_units=sum(a['tonic_units'] for a in aa),edge_spent=[a['edge_spent'] for a in aa],mass=[a['mass'] for a in aa],pair_outcomes=dict(both_qualified=sum(r['stock']==r['boost']=='qualified' for r in matched),both_refused=sum(r['stock']==r['boost']=='refused' for r in matched),boost_only=sum(r['stock']=='refused' and r['boost']=='qualified' for r in matched),stock_only=sum(r['stock']=='qualified' and r['boost']=='refused' for r in matched),boost_tonic_lower=sum(r['stock']==r['boost']=='qualified' and r['boost_tonic']<r['stock_tonic'] for r in matched),boost_tonic_higher=sum(r['stock']==r['boost']=='qualified' and r['boost_tonic']>r['stock_tonic'] for r in matched),exact_matched=len(matched),unmatched=sum(r['status']=='observed_pair' for r in pairs)-len(matched),no_safe_nonzero_budget_edge=sum(r['status']=='no_safe_nonzero_budget_edge' for r in pairs)),counts={k:sum(a['counts'][k] for a in aa) for k in aa[0]['counts']})
result=dict(scope='fresh controlled candidate native signed-edge/branch/tonic co-control; no speech, no learned routing benefit',committed=sum(o['committed'] for o in owners),speculative=sum(o['speculative'] for o in owners),training=60,warmup=24,extra_prep=96,aggregate=summary,owners=owners)
assert result['committed']==60+24+96+sum(a['committed'] for a in summary.values()) and result['speculative']==sum(a['speculative'] for a in summary.values())
print(json.dumps(result,indent=2))
