"""Detached equivalence of live wrapper to Y490 sealed prequential raw receipts.
No physical route, no new model fit, no native ticks.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y493.live import load_live,features_for_tick,digest
from experiments.knowledge_core_unification.yellow.y483.adapter import pre_features
FRESH=(27951,27953,27955,27957,27959,27961)

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.trace.read_bytes();trace=json.loads(raw);out=[]
 for score in ('voltage','phys'):
  for control in ('adaptive','frozen','shuffle'):
   by={(r['owner'],r['zone'],r['decision']['tick']):r for r in trace[score][control]};count=0;changes=0;owners=[]
   for seed in FRESH:
    archive=json.loads((a.directory/f'{seed}.json').read_text());assert archive['status']=='complete' and archive['seed']==seed;start=archive['rows'][0]['pre']['clock'][0];l=load_live(a.base,a.seal,score_mode=score,control=control,owner=seed,start_tick=start)
    for row in archive['rows']:
     tick=row['frame']['tick'];features=features_for_tick(row['pre'],tick,pre_features);pred=[l.predict({'pre':q}) for q in features];d=dict(tick=tick,pre_sha=digest(features),pred=pred);d['sha']=digest(d)
     for z,v in enumerate(pred):
      r=by[(seed,z,tick)];assert v['g_decision_sha']==r['decision']['sha'] and v['accepted']==r['decision']['accepted'] and v['threshold']==r['decision']['threshold']
     update=l.update_after(features,d,row['frame'])
     for z,u in enumerate(update['updates']):
      r=by[(seed,z,tick)];assert digest(u['update'])==digest(r['update']);count+=1;changes+=int(u['envelope_changed'])
    owners.append(dict(owner=seed,state_pins=l.state_pins(),envelope_changes=[q.learned_changes for q in l.states],updates=[q.count for q in l.states]))
   out.append(dict(score=score,control=control,exact_prediction_and_update=count,changes=changes,owners=owners));print(score,control,count,changes,flush=True)
 a.out.write_text(json.dumps(dict(scope='detached exact archive live-wrapper equivalence, no injected route or native ticks',trace_sha=sha256(raw).hexdigest(),models=out),indent=2))
if __name__=='__main__':main()
