"""Actual matched simulated ACh pulse × role sensory gain, stable native owner checkpoints."""
import argparse,json,collections
from pathlib import Path
import torch
from drift_run import setup,train_native,state,validate_state
from history_lane import history_setup,caseplan as history_caseplan
from lane_run import caseplan,same_source
from role_scope import RoleScope
from history_role import HistoryRoleScope
from chem_lane import chemical_query
from probe import clock,sha,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256

def structural(a):
 seed=a.seed;o,c,base,arc,hf,owners,data,positions,writer_ticks=setup(a,seed);before=state(c);b=clock(c);t=train_native(o,c,hf,owners,data,base,'factor','both_freeze',4);tr_ticks=clock(c)-b;st=state(c)
 prior=json.loads((a.drift_prior/f'drift_{seed}_both_freeze.json').read_text())['result'];assert t['projector_after']==prior['post_state']['W'] and st==prior['post_state'],(seed,st,prior['post_state'])
 prior_panel=next(p for p in prior['panels'] if p['donor']=='both_freeze');baseline={q['i']:q for q in prior_panel['queries'] if q['source_mode']=='off'}
 cases=caseplan(c,base,owners,data,seed);return o,c,base,hf,owners,data,positions,writer_ticks,tr_ticks,t,st,cases,baseline,False,1

def public(a):
 seed=a.seed;assert seed==180;o,c,base,hf,owners,data,positions,writer_ticks,arc=history_setup(a,seed,True);st=state(c);allcases=history_caseplan(base,owners,data,arc);cases=[];baseline={}
 for case,prior in allcases:
  if case[2] not in ('same_text','passive_alias','text_witness_conflict','gap','lexical'):continue
  baseline[len(cases)]=prior;cases.append(case)
 return o,c,base,hf,owners,data,positions,writer_ticks,0,None,st,cases,baseline,True,0

def evaluate(a):
 z=public(a) if a.public_events else structural(a);o,c,base,hf,owners,data,positions,writer_ticks,tr_ticks,t,st,cases,baseline,event_mode,extra=z;h=c.life.hippo.episodic;l=c.spiking_language_loop;idx=(HistoryRoleScope if event_mode else RoleScope)(c,h,hf,owners,event_mode=event_mode);rows=[]
 for i,case in enumerate(cases):
  group=[]
  for pulse in ('natural','ach_low','ach_high'):
   for mode in ('none','fixed','adaptive'):
    q=chemical_query(o,c,hf,owners,positions,*case,mode,idx,extra=extra,pulse=pulse);q.update(i=i,event_mode=event_mode);group.append(q)
    validate_state(state(c),st,st['W'])
    if pulse=='natural' and mode=='none' and i in baseline:
     x=baseline[i];assert q['source']==x['source'] and same_source(q,x) and q['decoder']==x['decoder'] and [d['full_logit_sha'] for d in q['distributions']]==[d['full_logit_sha'] for d in x['distributions']],(a.seed,i,q['decoder'],x['decoder'])
  for q in group[1:]:assert same_source(group[0],q) and group[0]['lease_owner']==q['lease_owner']
  rows.extend(group);print('chemical',a.seed,i,case[2],[(q['pulse'],q['source_mode'],q['decoder'],q['byte_complete']) for q in group],flush=True)
 return dict(seed=a.seed,event_mode=event_mode,base=base,owners=data,training=t,stable_state=st,queries=rows,training_ticks=clock(c),physical_ticks=base['physical_ticks']+writer_ticks+tr_ticks+sum(q['ticks'] for q in rows),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+len(rows)+(2*len(data)+sum(len(q['history']) for q in rows) if event_mode else 0),teacher_calls=base['teacher_calls'],writer_ticks=writer_ticks,role_training_ticks=tr_ticks)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--role-prior',type=Path,required=True);p.add_argument('--drift-prior',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--public-events',action='store_true');a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);r=evaluate(a);(a.dir/f'chem_{a.seed}{"_public" if a.public_events else ""}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
