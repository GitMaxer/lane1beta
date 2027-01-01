"""Post-seal held paired policy evaluation; no fit or parameter update."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y537.compute_prior import HELD
def run(directory,seal):
 se=json.loads(seal.read_bytes());req=se['status']=='sealed' and tuple(se['held_ids'])==HELD
 if not req:raise ValueError('fixed sealed held cohort')
 d=[json.loads((directory/f'panel_{s}.json').read_bytes()) for s in HELD]
 owners=[];stats={};paired=[];adaptive_pairs=[]
 for p in d:
  owners.append(dict(owner=p['owner'],status=p['status'],archive_sha=p['archive_sha'],physical_ticks=p['physical_ticks'],preview_ticks=p['preview_ticks'],admitted=p['admitted']))
  if not p['admitted']:continue
  rows=p['summary'];base={(r['source'],r['offset']):r for r in rows if r['mode']=='always'}
  if len(base)!=8:raise ValueError('8 fixed actual source/offset baseline attempts')
  fr={(r['source'],r['offset']):r for r in rows if r['mode']=='frozen'};ad={(r['source'],r['offset']):r for r in rows if r['mode']=='adaptive'}
  for k in sorted(fr.keys()&ad.keys()):
   a,b=ad[k],fr[k];adaptive_pairs.append(dict(owner=p['owner'],source=k[0],offset=k[1],frozen_field=b['field'],adaptive_field=a['field'],frozen_compute=b['route']+b['speculative'],adaptive_compute=a['route']+a['speculative'],frozen_route=b['route'],adaptive_route=a['route'],frozen_speculative=b['speculative'],adaptive_speculative=a['speculative'],changes=a['online_state_changes']))
  for r in rows:
   b=base[r['source'],r['offset']];m=r['mode'];s=stats.setdefault(m,dict(attempts=0,qualified=0,baseline_qualified=0,lost=0,gained=0,route=0,speculative=0,committed=0,full_wall_sec=0.,groups=0,positive_labels=0,negative_labels=0,learned_state_changes=0,matched_total_computations=0,baseline_total_computations=0,baseline_full_wall_sec=0.))
   s['attempts']+=1;s['qualified']+=r['field'];s['baseline_qualified']+=b['field'];s['lost']+=b['field'] and not r['field'];s['gained']+=r['field'] and not b['field'];s['route']+=r['route'];s['speculative']+=r['speculative'];s['committed']+=r['committed'];s['full_wall_sec']+=r['full_arm_wall_sec'];s['groups']+=r['group_boundaries'];s['positive_labels']+=r['positive'];s['negative_labels']+=r['labels']-r['positive'];s['learned_state_changes']+=r['online_state_changes'];s['matched_total_computations']+=r['route']+r['speculative'];s['baseline_total_computations']+=b['route']+b['speculative'];s['baseline_full_wall_sec']+=b['full_arm_wall_sec']
   paired.append(dict(owner=p['owner'],source=r['source'],offset=r['offset'],mode=m,baseline_field=b['field'],field=r['field'],baseline_route=b['route'],route=r['route'],baseline_preview=b['speculative'],preview=r['speculative'],field_error=r['field_error'],online_state_changes=r['online_state_changes']))
 for m,s in stats.items():
  s['computed_including_prelude']=s['committed']+s['speculative']
  s['relative_route_compute']=s['matched_total_computations']/s['baseline_total_computations'] if s['baseline_total_computations'] else None
  s['qualification']='baseline' if m=='always' else 'provisional_compute_and_wall_win' if s['baseline_qualified']>0 and s['lost']==0 and s['matched_total_computations']<s['baseline_total_computations'] and s['full_wall_sec']<s['baseline_full_wall_sec'] else 'compute_only_no_wall_advantage' if s['baseline_qualified']>0 and s['lost']==0 and s['matched_total_computations']<s['baseline_total_computations'] else 'not_superior'
 return dict(seal_sha=sha256(seal.read_bytes()).hexdigest(),owners=owners,total_committed=sum(p['physical_ticks'] for p in d),total_speculative=sum(p['preview_ticks'] for p in d),modes=stats,paired=paired,adaptive_vs_frozen=adaptive_pairs)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.directory,a.seal);a.out.write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='paired'}))
