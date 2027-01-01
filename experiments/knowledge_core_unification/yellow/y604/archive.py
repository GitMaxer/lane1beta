import argparse,json,hashlib
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y597.archive import cal
from experiments.knowledge_core_unification.yellow.y598.score import LOCK
from experiments.knowledge_core_unification.yellow.y604.model import GRID,run_owner,summarize
from experiments.knowledge_core_unification.yellow.y557.plan import events
from experiments.knowledge_core_unification.yellow.y485.online import digest
CAL=(28541,28543);HELD=(28571,28573,28577)
def load(directory,seed):
    a=json.loads((directory/f'{seed}.audit.json').read_text());raw=(directory/f'{seed}.natural.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==a['observation_sha'];out=[]
    for i,line in enumerate(raw.splitlines()):
        r=json.loads(line);p=r['pre'];f=r['frame'];assert f['tick']==p['tick']+1 and p['phase']=='awake';ev=events(f,f['tick'],4,2);out.append((p,f['active'],ev))
    assert len(out)==a['observation_ticks']==2048;return out,a['observation_sha']
def calibrate(directory,route_lock):
    seal,rw,base=cal(directory);assert digest(seal)==digest(route_lock) and seal['seal']==LOCK;loaded=[load(directory,s) for s in CAL];rows=[r for r,p in loaded];grid=[]
    for eta in GRID:
        v=[run_owner(r,rw,base[1],eta)[0] for r in rows];grid.append(dict(eta=eta,cal_nll=float(np.mean([summarize(x['logistic'])['nll'] for x in v]))))
    best=min(grid,key=lambda x:(x['cal_nll'],x['eta']));ew=None;eb=None
    for r in rows:
        s,ew,b,bc=run_owner(r,rw,base[1],best['eta'],ew,eb);eb=(b,bc)
    out=dict(route_cal_seal=LOCK,event_cal_seeds=CAL,event_cal_archive_sha=[p for r,p in loaded],grid=grid,chosen=best,event_weight_sha=hashlib.sha256(ew.tobytes()).hexdigest(),event_baseline_sha=digest([v.tolist() for v in eb]),physical_authority=False);out['seal']=digest(out);return out,rw,base[1],ew,eb

def held(cal_dir,held_dir,route_lock,event_lock):
    seal,rw,rb,ew,eb=calibrate(cal_dir,route_lock);assert digest(seal)==digest(event_lock);owners=[];all_s={};halves=[{},{}]
    for seed in HELD:
        rows,sha=load(held_dir,seed);s,*_=run_owner(rows,rw,rb,seal['chosen']['eta'],ew,eb);f,*_=run_owner(rows,rw,rb,seal['chosen']['eta'],ew,eb,freeze=True);s['frozen_logistic']=f['logistic'];m={k:summarize(v) for k,v in s.items()};best=min((k for k in m if 'beta' in k),key=lambda k:(m[k]['nll'],k));g=(m[best]['nll']-m['logistic']['nll'])/m[best]['nll'];owners.append(dict(seed=seed,archive_sha=sha,metrics=m,best_baseline=best,gain=g))
        for k,v in s.items():all_s.setdefault(k,[]).extend(v);halves[0].setdefault(k,[]).extend(v[:1024]);halves[1].setdefault(k,[]).extend(v[1024:])
    m={k:summarize(v) for k,v in all_s.items()};h=[{k:summarize(v) for k,v in x.items()} for x in halves];best=min((k for k in m if 'beta' in k),key=lambda k:(m[k]['nll'],k));gain=(m[best]['nll']-m['logistic']['nll'])/m[best]['nll'];ok=gain>=.05 and m['logistic']['brier']<=m[best]['brier'] and all(o['gain']>0 for o in owners) and sum(o['gain']>=.05 for o in owners)>=2 and all(x['logistic']['nll']<x[best]['nll'] for x in h) and m['logistic']['nll']<m['frozen_logistic']['nll']
    return dict(cal=seal,owners=owners,pooled=m,halves=h,best_baseline=best,pooled_gain=gain,strict_diagnostic_potential=bool(ok),fresh_prospective=False,physical_authority=False,additional_ticks=0)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('cal','held'));p.add_argument('cal',type=Path);p.add_argument('held',type=Path);p.add_argument('route_lock',type=Path);p.add_argument('event_lock',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();rl=json.loads(a.route_lock.read_text())
 if a.stage=='cal':s,*_=calibrate(a.cal,rl);a.event_lock.write_text(json.dumps(s,indent=2));print(s['chosen'],s['seal'])
 else:d=held(a.cal,a.held,rl,json.loads(a.event_lock.read_text()));a.out.write_text(json.dumps(d,indent=2));print(d['pooled'],d['pooled_gain'],d['strict_diagnostic_potential'])
