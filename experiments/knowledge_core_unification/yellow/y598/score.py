"""Locked CAL initialization, separate fresh owner prequential evaluation."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y597.archive import cal
from experiments.knowledge_core_unification.yellow.y597.model import run_owner,summarize
from experiments.knowledge_core_unification.yellow.y485.online import digest
SEEDS=(28571,28573,28577);LOCK='e3a01b7d8603682dae703ba43ed7121f2dc7bf4160237517b472732a6a5d4497'

def load(directory,seed):
    a=json.loads((directory/f'{seed}.audit.json').read_text());raw=(directory/f'{seed}.natural.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==a['observation_sha']
    rows=[]
    for i,s in enumerate(raw.splitlines()):
        r=json.loads(s);p=r['pre'];assert p['tick']==28+i and r['frame']['tick']==p['tick']+1
        rows.append(dict(pre={k:p[k] for k in ('phase','atp','ado','previous_load','previous_ca_by_zone')},active=r['frame']['active']))
    assert len(rows)==a['observation_ticks'];return rows,a

def evaluate(cal_directory,fresh_directory,lock):
    seal,w,base=cal(cal_directory);assert digest(seal)==digest(lock) and seal['seal']==LOCK and seal['chosen']['eta']==.3 and seal['chosen']['temp']==1.
    owners=[];all_scores={k:[] for k in ('uniform','empirical','markov','gibbs','frozen_gibbs')};half_scores=[{k:[] for k in all_scores} for _ in range(2)]
    for seed in SEEDS:
        rows,a=load(fresh_directory,seed);s,*_=run_owner(rows,.3,1.,w,base);f,*_=run_owner(rows,.3,1.,w,base,freeze=True);s['frozen_gibbs']=f['gibbs']
        metrics={k:summarize(v) for k,v in s.items()};best=min(('uniform','empirical','markov'),key=lambda k:(metrics[k]['nll'],k));g=metrics['gibbs'];b=metrics[best];gain=(b['nll']-g['nll'])/b['nll'];owners.append(dict(seed=seed,raw_sha=a['raw_sha'],observation_sha=a['observation_sha'],observation_stop=a['observation_stop'],committed=a['committed'],speculative=a['speculative'],metrics=metrics,best_baseline=best,gain=gain))
        for k,v in s.items():
            all_scores[k].extend(v);half_scores[0][k].extend(v[:1024]);half_scores[1][k].extend(v[1024:])
    metrics={k:summarize(v) for k,v in all_scores.items()};halves=[{k:summarize(v) for k,v in h.items() if v} for h in half_scores];best=min(('uniform','empirical','markov'),key=lambda k:(metrics[k]['nll'],k));g=metrics['gibbs'];b=metrics[best];gain=(b['nll']-g['nll'])/b['nll']
    coverage=all(o['metrics']['gibbs']['rows']==2048 and o['observation_stop']=='horizon_no_eligible_crossing' for o in owners);passes=coverage and gain>=.05 and g['brier']<=b['brier'] and all(o['gain']>0 for o in owners) and sum(o['gain']>=.05 for o in owners)>=2 and all(h['gibbs']['nll']<h[best]['nll'] for h in halves) and g['nll']<metrics['frozen_gibbs']['nll']
    return dict(cal_seal=LOCK,owners=owners,pooled=metrics,halves=halves,best_baseline=best,pooled_relative_nll_gain=gain,full_observation_coverage=coverage,strict_fresh_propensity_potential=bool(passes),committed=sum(o['committed'] for o in owners),speculative=sum(o['speculative'] for o in owners),physical_authority=False,production_activation=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('cal',type=Path);p.add_argument('fresh',type=Path);p.add_argument('lock',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d=evaluate(a.cal,a.fresh,json.loads(a.lock.read_text()));a.out.write_text(json.dumps(d,indent=2));print({k:v for k,v in d.items() if k not in ('owners','halves')})
