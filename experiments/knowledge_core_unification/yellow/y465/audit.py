"""Reproducible compact audit of unmodified Y465 native receipts."""
import argparse,hashlib,json
from pathlib import Path

def audit(directory):
 result={'panels':[],'ticks':0,'attempts':0}
 for seed in (27591,27593,27597):
  for arm in ('stock','protected'):
   p=Path(directory)/f'{seed}-{arm}.json';raw=p.read_bytes();d=json.loads(raw);assert d['seed']==seed and d['arm']==arm
   panel={'seed':seed,'arm':arm,'sha256':hashlib.sha256(raw).hexdigest(),'status':d['status'],'stages':[],'ticks':0,'attempts':0}
   for s in d['stages']:
    inf={'phase':s['phase'],'status':s['status'],'training_ticks':s['training_ticks'],'poles':s['poles'],'reads':{},'solves':[{k:v for k,v in x.items() if k in ('status','actual_norm','exact_cap','old_fit_logits','actual_margins','candidate_sha')} for x in s['solves']]};panel['ticks']+=s['training_ticks']
    groups=dict(s['arms']);groups.update({k:s[k] for k in ('fit_prior','fit_candidate','fit_joint') if k in s})
    for key,v in groups.items():
     r=v['report'];assert v['rollback_exact'] and r['registered_vocab_count']==50257 and r['physical_ticks']==sum(x['physical_ticks'] for x in r['rows']);assert r['observed_rollout_receipts_verified']
     panel['ticks']+=r['physical_ticks'];panel['attempts']+=len(r['rows']);inf['reads'][key]={'ticks':r['physical_ticks'],'rows':[{'id':x['case_id'],'phase':x['family_id'],'response':x['observed_output'],'correct':x['completed_correct'],'eos':x['learned_eos'],'first_event':bool(next(z for z in v['rows'] if z['id']==x['case_id'] and z['position']==0)['native_eventful'])} for x in r['rows']]}
    panel['stages'].append(inf)
   result['ticks']+=panel['ticks'];result['attempts']+=panel['attempts'];result['panels'].append(panel)
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('out');a=p.parse_args();Path(a.out).write_text(json.dumps(audit(a.directory),separators=(',',':'))+'\n')
