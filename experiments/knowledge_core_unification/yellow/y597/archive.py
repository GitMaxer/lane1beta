"""Archive-only CAL-sealed prequential stock diagnostic, weights stay local."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y597.model import GRID,run_owner,summarize
from experiments.knowledge_core_unification.yellow.y485.online import digest
CAL=(28541,28543);HELD=28547

def load(directory,seed):
    a=json.loads((directory/f'{seed}.audit.json').read_text());raw=(directory/f'{seed}.natural.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==a['observation_sha'] and a['observation_ticks']==2048
    rows=[]
    for i,s in enumerate(raw.splitlines()):
        r=json.loads(s);p=r['pre'];assert p['tick']==28+i and r['frame']['tick']==p['tick']+1 and r['classification']=='continue'
        rows.append(dict(pre={k:p[k] for k in ('phase','atp','ado','previous_load','previous_ca_by_zone')},active=r['frame']['active']))
    return rows,a['observation_sha']

def cal(directory):
    loaded=[load(directory,s) for s in CAL];rows=[r for r,p in loaded];scores=[]
    for eta,temp in GRID:
        v=[run_owner(r,eta,temp)[0] for r in rows];nll=float(np.mean([summarize(x['gibbs'])['nll'] for x in v]));scores.append(dict(eta=eta,temp=temp,mean_cal_nll=nll,owners=[summarize(x['gibbs']) for x in v]))
    chosen=min(scores,key=lambda a:(a['mean_cal_nll'],a['eta'],a['temp']));eta,temp=chosen['eta'],chosen['temp'];weights=None;base=None;cal_detail=[]
    for r in rows:
        v,weights,c1,c2=run_owner(r,eta,temp,weights,base);base=(c1,c2);cal_detail.append({k:summarize(a) for k,a in v.items()})
    out=dict(cal_seeds=CAL,cal_archive_sha=[p for r,p in loaded],grid=scores,chosen=chosen,cal_sequential=cal_detail,weight_sha=hashlib.sha256(weights.tobytes()).hexdigest(),baseline_sha=digest([x.tolist() for x in base]),candidate_selected_only_cal=True);out['seal']=digest(out);return out,weights,base

def held(directory,locked):
    seal,w,base=cal(directory);assert digest(seal)==digest(locked),'actual CAL seal reproduced before held labels';r,p=load(directory,HELD);eta,temp=seal['chosen']['eta'],seal['chosen']['temp']
    a,*_=run_owner(r,eta,temp,w,base);f,*_=run_owner(r,eta,temp,w,base,freeze=True);a['frozen_gibbs']=f['gibbs'];all_metrics={k:summarize(v) for k,v in a.items()};halves=[{k:summarize(v[i:i+1024]) for k,v in a.items()} for i in (0,1024)]
    best=min(('uniform','empirical','markov'),key=lambda k:(all_metrics[k]['nll'],k));g=all_metrics['gibbs'];b=all_metrics[best];gain=(b['nll']-g['nll'])/b['nll'];ok=gain>=.05 and g['brier']<=b['brier'] and all(h['gibbs']['nll']<h[best]['nll'] for h in halves) and g['nll']<all_metrics['frozen_gibbs']['nll']
    return dict(cal=seal,held_seed=HELD,held_archive_sha=p,metrics=all_metrics,halves=halves,best_baseline=best,relative_held_nll_gain=gain,strict_diagnostic_potential=bool(ok),fresh_prospective=False,physical_authority=False,additional_ticks=0)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('cal','held'));p.add_argument('raw',type=Path);p.add_argument('lock',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
 if a.stage=='cal':s,*_=cal(a.raw);a.lock.write_text(json.dumps(s,indent=2));print(s['chosen'],s['seal'])
 else:r=held(a.raw,json.loads(a.lock.read_text()));a.out.write_text(json.dumps(r,indent=2));print(r['metrics'],r['relative_held_nll_gain'],r['strict_diagnostic_potential'])
