"""Frozen CAL locks, fresh independent actual stock-event labels."""
import argparse,json,hashlib,copy
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y604.archive import calibrate
from experiments.knowledge_core_unification.yellow.y557.plan import events
from experiments.knowledge_core_unification.yellow.y604.model import run_owner,summarize
from experiments.knowledge_core_unification.yellow.y485.online import digest
SEEDS=(28601,28603,28607);EVENT_LOCK='b4c22108af880d4995cb1b01bb5960733dc1b26eee4a9fdb8e6e277749321f16'
def load(directory,seed):
 a=json.loads((directory/f'{seed}.audit.json').read_text());raw=(directory/f'{seed}.natural.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==a['observation_sha'];out=[]
 for i,line in enumerate(raw.splitlines()):
  r=json.loads(line);p=r['pre'];f=r['frame'];assert r['context_index']==(i//8)%4 and f['tick']==p['tick']+1 and p['phase']=='awake';out.append((p,f['active'],events(f,f['tick'],4,2)))
 assert 0<len(out)==a['observation_ticks']<=2048;return out,a['observation_sha']

def evaluate(caldir,fresh,route_lock,event_lock):
 seal,rw,rb,ew,eb=calibrate(caldir,route_lock);assert digest(seal)==digest(event_lock) and seal['seal']==EVENT_LOCK and seal['chosen']['eta']==.6;owners=[];all_s={};halves=[{},{}];contexts=[{} for _ in range(4)];switch={}
 for seed in SEEDS:
  rows,sha=load(fresh,seed);a=json.loads((fresh/f'{seed}.audit.json').read_text());s,*_=run_owner(rows,rw,rb,.6,ew,eb);f,*_=run_owner(rows,rw,rb,.6,ew,eb,freeze=True);s['frozen_logistic']=f['logistic'];m={k:summarize(v) for k,v in s.items()};best=min((k for k in m if 'beta' in k),key=lambda k:(m[k]['nll'],k));g=(m[best]['nll']-m['logistic']['nll'])/m[best]['nll'];owners.append(dict(seed=seed,archive_sha=sha,raw_sha=a['raw_sha'],observation_stop=a['observation_stop'],committed=a['committed'],speculative=a['speculative'],metrics=m,best_baseline=best,gain=g))
  for k,v in s.items():
   all_s.setdefault(k,[]).extend(v);halves[0].setdefault(k,[]).extend(v[:1024]);halves[1].setdefault(k,[]).extend(v[1024:])
   for j in range(4):contexts[j].setdefault(k,[]).extend([x for i,x in enumerate(v) if (i//8)%4==j])
   switch.setdefault(k,[]).extend([x for i,x in enumerate(v) if i>0 and i%8==0])
 m={k:summarize(v) for k,v in all_s.items()};h=[{k:summarize(v) for k,v in x.items() if v} for x in halves];best=min((k for k in m if 'beta' in k),key=lambda k:(m[k]['nll'],k));gain=(m[best]['nll']-m['logistic']['nll'])/m[best]['nll'];coverage=all(o['metrics']['logistic']['rows']==2048 and o['observation_stop']=='horizon_no_eligible_crossing' for o in owners);ok=coverage and gain>=.05 and m['logistic']['brier']<=m[best]['brier'] and all(o['gain']>0 for o in owners) and sum(o['gain']>=.05 for o in owners)>=2 and all(x['logistic']['nll']<x[best]['nll'] for x in h) and m['logistic']['nll']<m['frozen_logistic']['nll']
 return dict(event_cal_seal=EVENT_LOCK,owners=owners,pooled=m,halves=h,best_baseline=best,pooled_gain=gain,full_observation_coverage=coverage,strict_archived_varied_event_potential=bool(ok),contexts=[{k:summarize(v) for k,v in c.items()} for c in contexts],switch_first={k:summarize(v) for k,v in switch.items()},already_counted_committed=sum(o['committed'] for o in owners),committed=0,speculative=0,physical_authority=False,production_activation=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('cal',type=Path);p.add_argument('fresh',type=Path);p.add_argument('route_lock',type=Path);p.add_argument('event_lock',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d=evaluate(a.cal,a.fresh,json.loads(a.route_lock.read_text()),json.loads(a.event_lock.read_text()));a.out.write_text(json.dumps(d,indent=2));print({k:v for k,v in d.items() if k not in ('owners','halves')})
