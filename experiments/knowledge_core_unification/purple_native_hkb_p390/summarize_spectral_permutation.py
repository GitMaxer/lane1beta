"""Audit sealed source class-identity × nuisance form diversity, no physical ticks."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from .spectral_permutation import SEEDS,ARMS,WAVES,CHECKS,MAPS,fit_gate,NEG,schedule,panels,remap
from .spectral_birth import SOURCE_LABELS,OLD,OLD_HELD,A,B
from .summarize_local_margin_birth import compare_terminal
from .summarize_prospective_32 import first_loss

def h(s):return hashlib.sha256(s.encode()).hexdigest()
BASE={h(q):(name,t)for q,t in OLD+OLD_HELD+A+B for name,lab in SOURCE_LABELS if lab==t}
assert len(BASE)==27
FIT={h(q)for q,t in OLD}
def panel(rows,arm):
 c=Counter();ids=defaultdict(Counter);classes=defaultdict(Counter);mapping=MAPS[arm.split('-')[0]]
 for r in rows:
  identity,lab=BASE[r['source']];target=mapping[lab];loss=first_loss(r)
  for tally in (c,ids[identity],classes[target]):
   tally['rows']+=1;tally['correct']+=r['free_correct'];tally[loss]+=1;tally['teacher_event']+=r['teacher'].get('event')is True;tally['teacher_top1']+=r['teacher'].get('top1')is True;tally['teacher_eos']+=r['teacher'].get('eos')is True;tally['teacher_full_vocab']+=r['teacher'].get('candidate_count')==50257
 return dict(n=len(rows),correct=c['correct'],tally=dict(c),by_identity={k:dict(v)for k,v in ids.items()},by_expected_label={k:dict(v)for k,v in classes.items()})
def read(root,seed,arm):
 p=root/f'spectral-permutation-{arm}-{seed}.json';b=p.with_suffix('.B-sealed.json');n=p.with_suffix('.negative-sealed.json')
 if not p.is_file():return None
 q=json.loads(p.read_text());confirm=json.loads(b.read_text());negative=json.loads(n.read_text())
 assert hashlib.sha256(b.read_bytes()).hexdigest()==q['confirmation_sha']and hashlib.sha256(n.read_bytes()).hexdigest()==q['negative_sha']
 assert q['final_pin']==confirm['pin']==negative['pin']and q['seed']==confirm['seed']==negative['seed']==seed and q['arm']==confirm['arm']==negative['arm']==arm
 assert q['stop_wave']==confirm['wave']==negative['wave']==WAVES and len(q['waves'])==len(q['training_records'])==WAVES
 mapping=MAPS[arm.split('-')[0]];assert q['source_map']==mapping and q['fit_view_count']==(3 if arm.endswith('diverse')else 1) and q['initial_default_pin']==q['initial_pin'] and q['full_terminal_pin']==q['final_pin']
 groups=dict(q['groups'],confirmation=confirm['rows']);groups['fit_terminal']=[r for r in groups['old']if r['source']in FIT];groups['held_old']=[r for r in groups['old']if r['source']not in FIT]
 assert q['qualified']==all(sum(r['free_correct']for r in groups[g])==9 for g in ('old','monitor'))
 token_by_label={}
 for (g,source),name in zip(panels(arm),('old','monitor','confirmation')):
  for r,(prompt,lab)in zip(groups[name],source,strict=True):
   assert r['source']==h(prompt) and len(r['target'])==1
   token_by_label.setdefault(lab,r['target']);assert token_by_label[lab]==r['target']
 assert len(token_by_label)==3 and len({tuple(v)for v in token_by_label.values()})==3
 assert [c['wave']for c in q['fit_checks']]==list(CHECKS) and all(c['fit_gate']==fit_gate(c['rows'])for c in q['fit_checks'])and q['terminal_stock_config_exact']
 assert q['physical_ticks']==q['training_ticks']+q['fit_ticks']+q['terminal_ticks']+q['negative_ticks'] and negative['physical_ticks']==q['negative_ticks']==sum(r['physical_ticks']for r in negative['rows'])
 assert {r['source']for r in negative['rows']}=={h(p)for p in NEG}and all(not r['source_authority']and not r['execution_permitted']for r in negative['rows'])
 tally=Counter();fit_hashes=set();target_count=Counter()
 for i,(w,record)in enumerate(zip(q['waves'],q['training_records']),1):
  cases=schedule(i,arm);assert w['wave']==record['wave']==i and w['case_hashes']==[h(p)for p,t in cases]and w['teacher_target_tokens']==[token_by_label[t]for p,t in cases]
  fit_hashes.update(w['case_hashes']);target_count.update(t for p,t in cases);rows=record['tokens'];assert sum(r['physical_frames']for r in rows)==w['physical_language_frames']
  for r in rows:
   assert r['physical_frames']==len(r['frames'])and r['actual_mesh_event']==any(f['actual_zonal_winners']>0 for f in r['frames'])
   tally['tokens']+=1;tally['frames']+=r['physical_frames'];tally['events']+=r['actual_mesh_event']
   phase='onset'if r['position']==0 else 'continuation'if r['position']==1 else 'other'
   tally[phase+'_tokens']+=1;tally[phase+'_events']+=r['actual_mesh_event']
  assert sum(r['position']==0 and r['actual_mesh_event']for r in rows)==w['actual_onset_mesh_events'] and sum(r['position']==1 and r['actual_mesh_event']for r in rows)==w['actual_continuation_mesh_events']
  tally['SLL_updates']+=w['updates']or 0;tally['SLL_eventless']+=w['eventless']or 0
 assert sum(w['ticks']for w in q['waves'])==q['training_ticks'] and len(fit_hashes)==6*q['fit_view_count'] and set(target_count.values())=={60}
 terminal={}
 for g in ('old','monitor','confirmation'):
  same_identity_order=Counter();terminal[g]=[]
  for r in groups[g]:
   identity,lab=BASE[r['source']];form_index=same_identity_order[identity];same_identity_order[identity]+=1
   terminal[g].append(dict(source=r['source'],identity=identity,expected_label=mapping[lab],form_index=form_index,first_loss=first_loss(r),correct=r['free_correct'],physical_ticks=r['free_physical_ticks'],whole_row_sha=hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':')).encode()).hexdigest()))
  assert set(same_identity_order.values())=={3}
 return dict(seed=seed,arm=arm,qualified=q['qualified'],initial_default_pin=q['initial_default_pin'],initial_matrix_sha=q['initial_matrix_sha'],source_map=mapping,token_by_label=token_by_label,training_examples=6*q['stop_wave'],unique_fit_prompts=len(fit_hashes),physical_ticks=q['physical_ticks'],training_ticks=q['training_ticks'],fit_ticks=q['fit_ticks'],terminal_ticks=q['terminal_ticks'],negative_ticks=q['negative_ticks'],groups={g:panel(v,arm)for g,v in groups.items()},checks={str(c['wave']):dict(physical_train_ticks=sum(w['ticks']for w in q['waves'][:c['wave']]),fit_gate=c['fit_gate'],fit=panel(c['rows'],arm))for c in q['fit_checks']},training_physical_tally=dict(tally),negative=dict(n=len(negative['rows']),spontaneous=sum(r['spontaneous_token']for r in negative['rows']),abstain_with_eos=sum(r['abstain_with_eos']for r in negative['rows']),natural_eos=sum(r['natural_eos']for r in negative['rows']),finish=Counter(r['finish']for r in negative['rows']),full_vocab_steps=sum(z['count']==50257 for r in negative['rows']for z in r['score_trace'])),terminal_rows=terminal)
def by_label_pair(a,b):
 # Same output label and form index, different identity when mapping is permuted.
 left={(g,r['expected_label'],r['form_index']):r for g,rs in a['terminal_rows'].items()for r in rs};right={(g,r['expected_label'],r['form_index']):r for g,rs in b['terminal_rows'].items()for r in rs}
 assert left.keys()==right.keys()and len(left)==27
 c=Counter();labels=defaultdict(Counter)
 for k,x in left.items():
  y=right[k];assert x['identity']!=y['identity']
  for cc in (c,labels[k[1]]):cc['rows']+=1;cc['both_correct']+=x['correct']and y['correct'];cc['both_wrong']+=not x['correct']and not y['correct'];cc['gain']+=not x['correct']and y['correct'];cc['loss']+=x['correct']and not y['correct'];cc[x['first_loss']+' -> '+y['first_loss']]+=1
 return dict(tally=dict(c),by_label={k:dict(v)for k,v in labels.items()})
def summarize(root):
 entries={(s,a):r for s in SEEDS for a in ARMS if (r:=read(root,s,a))is not None};rs=list(entries.values());pairs=[]
 for seed in SEEDS:
  for a,b,scope in [('original-repeat','original-diverse','diversity original'),('permuted-repeat','permuted-diverse','diversity permuted'),('original-repeat','permuted-repeat','permutation repeated'),('original-diverse','permuted-diverse','permutation diverse')]:
   if (seed,a)not in entries or (seed,b)not in entries:continue
   x,y=entries[seed,a],entries[seed,b];checks=list(x['checks'].values());other=list(y['checks'].values())
   pairs.append(dict(seed=seed,comparison=scope,arms=[a,b],exact_initial_default_pin=x['initial_default_pin']==y['initial_default_pin'],exact_initial_matrix=x['initial_matrix_sha']==y['initial_matrix_sha'],actual_training_ticks_equal=x['training_ticks']==y['training_ticks'],training_ticks={a:x['training_ticks'],b:y['training_ticks']},training_examples={a:x['training_examples'],b:y['training_examples']},checkpoints=[dict(physical_train_ticks={a:c['physical_train_ticks'],b:d['physical_train_ticks']},actual_match=c['physical_train_ticks']==d['physical_train_ticks'])for c,d in zip(checks,other,strict=True)],qualification={a:x['qualified'],b:y['qualified']},old={a:x['groups']['old']['correct'],b:y['groups']['old']['correct']},A={a:x['groups']['monitor']['correct'],b:y['groups']['monitor']['correct']},B={a:x['groups']['confirmation']['correct'],b:y['groups']['confirmation']['correct']},same_identity_prompt_terminal_transitions=compare_terminal(x,y),same_expected_label_other_identity=by_label_pair(x,y)if scope.startswith('permutation')else None,negative={a:x['negative'],b:y['negative']},training_physics={a:x['training_physical_tally'],b:y['training_physical_tally']}))
 return dict(scope='fresh default-stock factorial source permutation and fit-only nuisance form exposure',completed=len(rs),planned=len(SEEDS)*len(ARMS),physical_ticks=sum(r['physical_ticks']for r in rs),qualifications={arm:sum(r['qualified']for r in rs if r['arm']==arm)for arm in ARMS},arms=rs,pairs=pairs)
def main():
 p=argparse.ArgumentParser();p.add_argument('receipts',type=Path);a=p.parse_args();print(json.dumps(summarize(a.receipts),sort_keys=True,indent=2))
if __name__=='__main__':main()
