"""Audit fixed actual-compute and optional same-exposure source portability."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
from .full_window_portability import SEEDS,ARMS,WAVES,CHECKS,fit_gate,NEG
from .spectral_balanced import schedule
from .summarize_spectral_first_loss import panel,FIT
from .summarize_local_margin_birth import compare_terminal
from .summarize_prospective_32 import first_loss
def read(root,seed,arm):
 p=root/f'full-window-portability-{arm}-{seed}.json';b=p.with_suffix('.B-sealed.json');n=p.with_suffix('.negative-sealed.json')
 if not p.is_file():return None
 q=json.loads(p.read_text());confirm=json.loads(b.read_text());negative=json.loads(n.read_text())
 assert hashlib.sha256(b.read_bytes()).hexdigest()==q['confirmation_sha']and hashlib.sha256(n.read_bytes()).hexdigest()==q['negative_sha']
 assert q['final_pin']==confirm['pin']==negative['pin']and q['seed']==confirm['seed']==negative['seed']==seed and q['arm']==confirm['arm']==negative['arm']==arm
 assert q['stop_wave']==confirm['wave']==negative['wave']==WAVES[arm] and len(q['waves'])==len(q['training_records'])==WAVES[arm]
 assert all(r['wave']==i and r['case_hashes']==[hashlib.sha256(prompt.encode()).hexdigest()for prompt,label in schedule(i,'balanced-original')]for i,r in enumerate(q['waves'],1))
 assert [c['wave']for c in q['fit_checks']]==list(CHECKS[arm]) and all(c['fit_gate']==fit_gate(c['rows'])for c in q['fit_checks'])and q['terminal_stock_config_exact']
 groups=dict(q['groups'],confirmation=confirm['rows']);groups['fit_terminal']=[r for r in groups['old']if r['source']in FIT];groups['held_old']=[r for r in groups['old']if r['source']not in FIT]
 assert q['qualified']==all(sum(r['free_correct']for r in groups[g])==9 for g in ('old','monitor'))
 assert q['physical_ticks']==q['training_ticks']+q['fit_ticks']+q['terminal_ticks']+q['negative_ticks']
 assert negative['physical_ticks']==q['negative_ticks']==sum(r['physical_ticks']for r in negative['rows'])
 assert {r['source']for r in negative['rows']}=={hashlib.sha256(p.encode()).hexdigest()for p in NEG}and all(not r['source_authority']and not r['execution_permitted']for r in negative['rows'])
 tally=Counter()
 for w,record in zip(q['waves'],q['training_records']):
  assert w['wave']==record['wave'];rows=record['tokens'];assert sum(r['physical_frames']for r in rows)==w['physical_language_frames']
  for r in rows:
   assert r['physical_frames']==len(r['frames'])and r['actual_mesh_event']==any(f['actual_zonal_winners']>0 for f in r['frames'])
   if arm.startswith('full'):assert r['physical_frames']==4
   tally['tokens']+=1;tally['frames']+=r['physical_frames'];tally['events']+=r['actual_mesh_event']
   phase='onset'if r['position']==0 else 'continuation'if r['position']==1 else 'other'
   tally[phase+'_tokens']+=1;tally[phase+'_events']+=r['actual_mesh_event'];tally[phase+'_frames']+=r['physical_frames']
  assert sum(r['position']==0 and r['actual_mesh_event']for r in rows)==w['actual_onset_mesh_events'] and sum(r['position']==1 and r['actual_mesh_event']for r in rows)==w['actual_continuation_mesh_events']
  tally['SLL_updates']+=w['updates']or 0;tally['SLL_eventless']+=w['eventless']or 0
 assert sum(w['ticks']for w in q['waves'])==q['training_ticks']
 return dict(seed=seed,arm=arm,qualified=q['qualified'],initial_default_pin=q['initial_default_pin'],initial_matrix_sha=q['initial_matrix_sha'],initial_config_pin=q['initial_pin'],training_examples=6*q['stop_wave'],physical_ticks=q['physical_ticks'],training_ticks=q['training_ticks'],fit_ticks=q['fit_ticks'],terminal_ticks=q['terminal_ticks'],negative_ticks=q['negative_ticks'],groups={g:panel(v)for g,v in groups.items()},checks={str(c['wave']):dict(physical_train_ticks=sum(w['ticks']for w in q['waves'][:c['wave']]),fit_gate=c['fit_gate'],fit=panel(c['rows']))for c in q['fit_checks']},training_physical_tally=dict(tally),negative=dict(n=len(negative['rows']),spontaneous=sum(r['spontaneous_token']for r in negative['rows']),abstain_with_eos=sum(r['abstain_with_eos']for r in negative['rows']),natural_eos=sum(r['natural_eos']for r in negative['rows']),finish=Counter(r['finish']for r in negative['rows']),full_vocab_steps=sum(z['count']==50257 for r in negative['rows']for z in r['score_trace'])),terminal_rows={g:[dict(source=r['source'],first_loss=first_loss(r),correct=r['free_correct'],physical_ticks=r['free_physical_ticks'],whole_row_sha=hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':')).encode()).hexdigest())for r in groups[g]]for g in ('old','monitor','confirmation')})
def summarize(root):
 entries={(s,a):r for s in SEEDS for a in ARMS if (r:=read(root,s,a))is not None};rs=list(entries.values());pairs=[]
 for seed in SEEDS:
  for a,b,scope in [('default30','full12','actual compute calendar'),('default30','full30','same exposure optional')]:
   if (seed,a)not in entries or (seed,b)not in entries:continue
   x,y=entries[seed,a],entries[seed,b];checks=list(x['checks'].values());other=list(y['checks'].values())
   pairs.append(dict(seed=seed,comparison=scope,arms=[a,b],exact_initial_default_pin=x['initial_default_pin']==y['initial_default_pin'],exact_initial_matrix=x['initial_matrix_sha']==y['initial_matrix_sha'],actual_training_ticks_equal=x['training_ticks']==y['training_ticks'],training_ticks={a:x['training_ticks'],b:y['training_ticks']},training_examples={a:x['training_examples'],b:y['training_examples']},checkpoints=[dict(physical_train_ticks={a:c['physical_train_ticks'],b:d['physical_train_ticks']},actual_match=c['physical_train_ticks']==d['physical_train_ticks'])for c,d in zip(checks,other,strict=True)],qualification={a:x['qualified'],b:y['qualified']},old={a:x['groups']['old']['correct'],b:y['groups']['old']['correct']},A={a:x['groups']['monitor']['correct'],b:y['groups']['monitor']['correct']},B={a:x['groups']['confirmation']['correct'],b:y['groups']['confirmation']['correct']},terminal_transitions=compare_terminal(x,y),negative={a:x['negative'],b:y['negative']},training_physics={a:x['training_physical_tally'],b:y['training_physical_tally']}))
 return dict(scope='new prospective full-window-only train to default stock portability, no recovery',primary_completed=sum(r['arm']!='full30'for r in rs),primary_planned=2*len(SEEDS),optional_completed=sum(r['arm']=='full30'for r in rs),optional_planned=len(SEEDS),physical_ticks=sum(r['physical_ticks']for r in rs),qualifications={arm:sum(r['qualified']for r in rs if r['arm']==arm)for arm in ARMS},arms=rs,pairs=pairs)
def main():
 p=argparse.ArgumentParser();p.add_argument('receipts',type=Path);a=p.parse_args();print(json.dumps(summarize(a.receipts),sort_keys=True,indent=2))
if __name__=='__main__':main()
