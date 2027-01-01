import json,sys
from pathlib import Path
from fractions import Fraction
p=Path(sys.argv[1])
owners=[json.loads((p/f'{s}_audited.json').read_text()) for s in (28381,28383,28387)]
keys=('v_a','v_d','v_s','ca','energy','branch_v','plateau')
summary={}
for gain in ('half','full'):
 arms=[o['arms'][gain] for o in owners]; assert all(a['status']=='complete' and a['ticks']==16 for a in arms)
 trajectories=[a['trajectory'] for a in arms]; rows=[r for t in trajectories for r in t]
 block=dict(arms=3,paired_ticks=len(rows),spike_difference_total=sum(r['own_spike_difference'] for r in rows),mesh_winner_difference_total=sum(r['mesh_winner_difference'] for r in rows),suppressed_l1=[a['acute']['suppressed_l1'] for a in arms],target_feedback_l2=[a['acute']['target_feedback_difference'] for a in arms],first_tick_nonzero_mesh=sum(t[0]['mesh_activity_difference']>0 for t in trajectories),last_tick_nonzero_mesh=sum(t[-1]['mesh_activity_difference']>0 for t in trajectories),all_nonzero_mesh_ticks=sum(r['mesh_activity_difference']>0 for r in rows),max_mesh_l2=max(r['mesh_activity_difference'] for r in rows),max_chemistry_abs=max(r['zone_chemistry_difference'] for r in rows),first_chemistry_abs=[t[0]['zone_chemistry_difference'] for t in trajectories],last_chemistry_abs=[t[-1]['zone_chemistry_difference'] for t in trajectories],compartment={})
 for k in keys:
  block['compartment'][k]=dict(first=[max(t[0]['compartments'][k]) for t in trajectories],last=[max(t[-1]['compartments'][k]) for t in trajectories],maximum=max(max(r['compartments'][k]) for r in rows),changed_ticks=sum(any(x>0 for x in r['compartments'][k]) for r in rows),first_local_only=all(all(v==0 for z,v in enumerate(t[0]['compartments'][k]) if z!=o['edge'][1]) for o,t in zip(owners,trajectories)))
 summary[gain]=block
for o in owners:
 assert Fraction(*o['arms']['full']['acute']['suppressed_l1'])==2*Fraction(*o['arms']['half']['acute']['suppressed_l1'])
 assert o['arms']['stock']['status']=='complete' and o['committed']==76 and o['speculative']==0
print(json.dumps(dict(scope='repeated Y569 owners; one controlled signed edge attenuation followed by stock continuation; no HKB injection, routing benefit or biological energy claim',committed=sum(o['committed'] for o in owners),training=60,warmup=24,actual_arm_ticks=144,speculative=0,all_attempts=9,arms_complete=9,paired_ticks=96,aggregate=summary,owners=[dict(seed=o["seed"],raw_sha=o["raw_sha"],prior_sha=o["prior_sha"],h_sha=o["h_sha"],committed=o["committed"],speculative=o["speculative"],edge=o["edge"],arms={k:dict(status=v["status"],ticks=v["ticks"]) for k,v in o["arms"].items()}) for o in owners]),indent=2))
