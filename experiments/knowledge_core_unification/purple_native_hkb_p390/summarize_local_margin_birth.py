"""Audit conditional native source training-only local margin cohort."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from .local_margin_birth import SEEDS,ARMS,CHECKS,fit_gate,stop_at
from .spectral_balanced import schedule
from .summarize_spectral_first_loss import panel,FIT
from .local_margin_match import same_dose
from .summarize_prospective_32 import first_loss
def read(root,seed,arm):
 p=root/f'local-margin-{arm}-{seed}.json';b=p.with_suffix('.B-sealed.json')
 if not p.is_file():return None
 q=json.loads(p.read_text());confirm=json.loads(b.read_text());assert hashlib.sha256(b.read_bytes()).hexdigest()==q['confirmation_sha']and q['final_pin']==confirm['pin']and q['seed']==confirm['seed']==seed and q['arm']==confirm['arm']==arm
 assert q['stop_wave']==confirm['wave']==32 and len(q['waves'])==len(q['writer_receipts'])==32
 assert all(r['wave']==i and r['case_hashes']==[hashlib.sha256(prompt.encode()).hexdigest()for prompt,label in schedule(i,'balanced-original')]for i,r in enumerate(q['waves'],1))
 assert [c['wave']for c in q['fit_checks']]==list(CHECKS) and all(c['fit_gate']==fit_gate(c['rows'])for c in q['fit_checks'])and q['hypothetical_fit_stop']==stop_at([(c['wave'],c['fit_gate'])for c in q['fit_checks']])
 groups=dict(q['groups'],confirmation=confirm['rows']);groups['fit_terminal']=[r for r in groups['old']if r['source']in FIT];groups['held_old']=[r for r in groups['old']if r['source']not in FIT]
 assert q['qualified']==all(sum(r['free_correct']for r in groups[g])==9 for g in ('old','monitor'))
 assert q['physical_ticks']==q['training_ticks']+q['fit_ticks']+q['terminal_ticks']
 tally=Counter();scope=Counter();marginal_norm=0.;native_delta_norm=0.;detached_cpu=0.;dose_max_error=0.
 for wave,entry in zip(q['waves'],q['writer_receipts']):
  assert entry['wave']==wave['wave'];rows=entry['rows'];tokens=entry['tokens']
  assert len(tokens)==wave['actual_onset_tokens']and sum(t['actual_mesh_event']for t in tokens)==wave['actual_onset_mesh_events']and sum(r['adjunct_applied']for r in rows)==wave['adjunct_writers']
  tally['physical_onset_tokens']+=len(tokens);tally['physical_onset_mesh_events']+=sum(t['actual_mesh_event']for t in tokens);tally['local_writers']+=len(rows)
  for r in rows:
   assert r['position']==0 and r['arm']==arm and r['native_writer_calls']==1 and r['mask_exact']and r['protected_weights_exact']and r['projector_exact_during_writer']and r['threshold_exact_during_writer']
   tally['exact_frame_join']+=r['physical_frame_join'];tally['local_silent']+=r['local_silent'];tally['eligible_actual_contact']+=r['eligible_actual_contact']
   if r['local_silent']:
    k='globally_eventful'if r.get('token_final_mesh_event')is True else 'globally_silent'if r.get('token_final_mesh_event')is False else 'unknown_frame_join'
    tally['local_silent_'+k]+=1
   c=r['detached_marginal_dose_calibration']
   if c is None:assert not r['adjunct_applied'];continue
   assert c['live_synapse_unchanged']and c['live_rng_unchanged']and r['actual_native_writer_matches_detached_prediction']
   detached_cpu+=c['detached_cpu_seconds'];tally['shadow_calls']+=c['shadow_calls'];admitted=c['admitted'];tally['matched_same_state_receipts']+=admitted
   if admitted:
    k='globally_eventful'if r.get('token_final_mesh_event')is True else 'globally_silent'if r.get('token_final_mesh_event')is False else 'unknown_frame_join'
    tally['matched_receipt_'+k]+=1
    assert same_dose(c['candidate_marginal'],c['chosen_marginal']);scope[c['sham_scope']]+=1
    dose_max_error=max(dose_max_error,abs(c['candidate_marginal']['norm']-c['chosen_marginal']['norm']))
   if r['adjunct_applied']:
    assert arm!='stock' and admitted and r['local_silent'] and r['real_soma_spikes']==0
    tally['adjunct_writes']+=1;tally['adjunct_joined']+=r['physical_frame_join'];tally['adjunct_token_actual_mesh_event']+=r.get('token_final_mesh_event')is True;tally['adjunct_token_actual_mesh_silence']+=r.get('token_final_mesh_event')is False;tally['adjunct_token_mesh_join_unknown']+=r.get('token_final_mesh_event')is None
    stats=c['candidate_marginal']if arm=='margin'else c['chosen_marginal'];tally['actual_marginal_sites']+=stats['sites'];tally['actual_marginal_rows']+=stats['rows'];marginal_norm+=stats['norm'];native_delta_norm+=r['actual_native_delta_norm']
   else:assert arm=='stock'or not admitted
 return dict(seed=seed,arm=arm,qualified=q['qualified'],initial_pin=q['initial_pin'],projector_sha=q['projector_sha'],hypothetical_fit_stop=q['hypothetical_fit_stop'],physical_ticks=q['physical_ticks'],training_ticks=q['training_ticks'],fit_ticks=q['fit_ticks'],terminal_ticks=q['terminal_ticks'],groups={g:panel(v)for g,v in groups.items()},checks={str(c['wave']):panel(c['rows'])for c in q['fit_checks']},writer_tally=dict(tally),sham_scope=dict(scope),actual_marginal_norm_sum=marginal_norm,actual_native_delta_norm_sum=native_delta_norm,detached_cpu_seconds=detached_cpu,max_same_state_norm_difference=dose_max_error,terminal_rows={g:[dict(source=r['source'],first_loss=first_loss(r),correct=r['free_correct'],physical_ticks=r['free_physical_ticks'],whole_row_sha=hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':')).encode()).hexdigest())for r in groups[g]]for g in ('old','monitor','confirmation')})
def compare_terminal(a,b):
 old={(g,r['source']):r for g,v in a['terminal_rows'].items()for r in v};new={(g,r['source']):r for g,v in b['terminal_rows'].items()for r in v};assert old.keys()==new.keys()and len(old)==27
 out=Counter();trans=Counter();groups=defaultdict(Counter)
 for k,x in old.items():
  y=new[k];trans[x['first_loss']+' -> '+y['first_loss']]+=1;g=groups[k[0]]
  for cc in (out,g):
   cc['rows']+=1;cc['whole_teacher_free_row_exact']+=x.get('whole_row_sha')is not None and x.get('whole_row_sha')==y.get('whole_row_sha');cc['prior_correct_retained']+=x['correct']and y['correct'];cc['prior_correct_lost']+=x['correct']and not y['correct'];cc['gain']+=not x['correct']and y['correct']
   if x['first_loss']=='no_native_event_at_onset':
    cc['stock_silence_rows']+=1;cc['silence_to_'+y['first_loss']]+=1
   if x['physical_ticks']==y['physical_ticks']:
    cc['equal_free_physical_ticks']+=1;cc['equal_tick_win']+=not x['correct']and y['correct'];cc['equal_tick_reverse']+=x['correct']and not y['correct']
 return dict(counts=dict(out),first_loss_transitions=dict(trans),by_group={k:dict(v)for k,v in groups.items()})
def summarize(root):
 rs=[r for seed in SEEDS for arm in ARMS if (r:=read(root,seed,arm))is not None];pairs=[]
 for seed in SEEDS:
  g={r['arm']:r for r in rs if r['seed']==seed}
  if len(g)!=len(ARMS):continue
  pairs.append(dict(seed=seed,exact_initial_pin=len({r['initial_pin']for r in g.values()})==1,exact_train_tick_dose=len({r['training_ticks']for r in g.values()})==1,terminal_projector_equal={a+' -> '+b:g[a]['projector_sha']==g[b]['projector_sha']for a,b in (('stock','margin'),('stock','sham'),('sham','margin'))},qualification={a:r['qualified']for a,r in g.items()},old={a:r['groups']['old']['correct']for a,r in g.items()},A={a:r['groups']['monitor']['correct']for a,r in g.items()},B={a:r['groups']['confirmation']['correct']for a,r in g.items()},actual_marginal_norm_sum={a:r['actual_marginal_norm_sum']for a,r in g.items()},writer_tally={a:r['writer_tally']for a,r in g.items()},terminal_transitions={a+' -> '+b:compare_terminal(g[a],g[b])for a,b in (('stock','margin'),('stock','sham'),('sham','margin'))}))
 return dict(scope='conditional fresh matched-calendar training-only actual local writer, terminal stock, no HKB target',completed=len(rs),planned=len(SEEDS)*len(ARMS),physical_ticks=sum(r['physical_ticks']for r in rs),qualifications={arm:sum(r['qualified']for r in rs if r['arm']==arm)for arm in ARMS},arms=rs,pairs=pairs)
def main():
 p=argparse.ArgumentParser();p.add_argument('receipts',type=Path);a=p.parse_args();print(json.dumps(summarize(a.receipts),sort_keys=True,indent=2))
if __name__=='__main__':main()
