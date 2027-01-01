"""Audit conditional native full-window training-only recovery, terminal default stock."""
import argparse,json,hashlib,math
from pathlib import Path
from collections import Counter
from .full_window_joint_birth import SEEDS,ARMS,CHECKS,fit_gate,stop_at
from .spectral_balanced import schedule
from .summarize_spectral_first_loss import panel,FIT
from .summarize_local_margin_birth import compare_terminal
from .summarize_prospective_32 import first_loss
def read(root,seed,arm):
 p=root/f'full-window-joint-{arm}-{seed}.json';b=p.with_suffix('.B-sealed.json')
 if not p.is_file():return None
 q=json.loads(p.read_text());confirm=json.loads(b.read_text());assert hashlib.sha256(b.read_bytes()).hexdigest()==q['confirmation_sha']and q['final_pin']==confirm['pin']and q['seed']==confirm['seed']==seed and q['arm']==confirm['arm']==arm
 assert q['stop_wave']==confirm['wave']==32 and len(q['waves'])==len(q['recovery_records'])==32
 assert all(r['wave']==i and r['case_hashes']==[hashlib.sha256(prompt.encode()).hexdigest()for prompt,label in schedule(i,'balanced-original')]for i,r in enumerate(q['waves'],1))
 assert [c['wave']for c in q['fit_checks']]==list(CHECKS) and all(c['fit_gate']==fit_gate(c['rows'])for c in q['fit_checks'])and q['hypothetical_fit_stop']==stop_at([(c['wave'],c['fit_gate'])for c in q['fit_checks']])and q['terminal_stock_config_exact']
 groups=dict(q['groups'],confirmation=confirm['rows']);groups['fit_terminal']=[r for r in groups['old']if r['source']in FIT];groups['held_old']=[r for r in groups['old']if r['source']not in FIT]
 assert q['qualified']==all(sum(r['free_correct']for r in groups[g])==9 for g in ('old','monitor'))
 assert q['physical_ticks']==q['training_ticks']+q['fit_ticks']+q['terminal_ticks']
 tally=Counter();token_rows={}
 for w,entry in zip(q['waves'],q['recovery_records']):
  assert w['wave']==entry['wave']
  rs=entry['tokens'];assert sum(r['actual_extra_windows']for r in rs)==w['actual_extra_windows']
  for r in rs:
   k=(w['wave'],r['token'],r['position']);assert k not in token_rows;token_rows[k]=r
   assert r['exact_full_frames']and r['actual_extra_windows']<=1 and r['actual_physical_ticks']==sum(z['physical_ticks']for z in r['windows'])
   assert (r['position']in (0,1)and arm!='full-stock')or not r['actual_extra_windows']
   tally['tokens']+=1;tally['full_frames']+=r['actual_physical_ticks'];tally['extra_windows']+=r['actual_extra_windows']
   if r['position']==0:
    tally['onset_tokens']+=1;tally['initial_onset_event']+=r['windows'][0]['final_zonal_event'];tally['final_onset_mesh_event']+=r['actual_mesh_event'];tally['initial_silent_to_event']+=not r['windows'][0]['final_zonal_event']and r['actual_mesh_event']
   if r['position']==1:
    tally['continuation_tokens']+=1;tally['initial_continuation_event']+=r['windows'][0]['final_zonal_event'];tally['final_continuation_mesh_event']+=r['actual_mesh_event'];tally['initial_continuation_silent_to_event']+=not r['windows'][0]['final_zonal_event']and r['actual_mesh_event']
   if r['actual_extra_windows']:
    a,b0=r['windows'];assert not a['final_zonal_event']and not b0['token_onset_event']and a['base_input_sha']==b0['base_input_sha']and math.isclose(b0['input_norm'],b0['presented_norm'],rel_tol=1e-6,abs_tol=1e-7)
    tally['extra_physical_ticks']+=b0['physical_ticks'];tally['extra_real_event']+=b0['final_zonal_event'];tally['extra_position_'+str(r['position'])]+=1
 return dict(seed=seed,arm=arm,qualified=q['qualified'],initial_pin=q['initial_pin'],initial_matrix_sha=q['initial_matrix_sha'],hypothetical_fit_stop=q['hypothetical_fit_stop'],physical_ticks=q['physical_ticks'],training_ticks=q['training_ticks'],fit_ticks=q['fit_ticks'],terminal_ticks=q['terminal_ticks'],groups={g:panel(v)for g,v in groups.items()},checks={str(c['wave']):panel(c['rows'])for c in q['fit_checks']},training_physical_tally=dict(tally),terminal_rows={g:[dict(source=r['source'],first_loss=first_loss(r),correct=r['free_correct'],physical_ticks=r['free_physical_ticks'])for r in groups[g]]for g in ('old','monitor','confirmation')}),token_rows
def summarize(root):
 entries={(s,a):r for s in SEEDS for a in ARMS if (r:=read(root,s,a))is not None};rs=[r for r,t in entries.values()];pairs=[]
 for seed in SEEDS:
  if not all((seed,a)in entries for a in ARMS):continue
  g={a:entries[seed,a][0]for a in ARMS};x=entries[seed,'recovery'][1];y=entries[seed,'sham'][1];common=x.keys()&y.keys();onset=[k for k in common if k[-1]in(0,1)]
  eq=[k for k in onset if x[k]['actual_physical_ticks']==y[k]['actual_physical_ticks']and x[k]['actual_extra_windows']==y[k]['actual_extra_windows']]
  extra=[k for k in eq if x[k]['actual_extra_windows']>0]
  exact_input=[k for k in extra if x[k]['windows'][0]['presented_input_sha']==y[k]['windows'][0]['presented_input_sha']]
  recovery=lambda k,a:not a[k]['windows'][0]['final_zonal_event']and a[k]['actual_mesh_event']
  pairs.append(dict(seed=seed,exact_initial_pin=len({r['initial_pin']for r in g.values()})==1,exact_initial_matrix=len({r['initial_matrix_sha']for r in g.values()})==1,exact_train_tick_dose=len({r['training_ticks']for r in g.values()})==1,qualification={a:r['qualified']for a,r in g.items()},old={a:r['groups']['old']['correct']for a,r in g.items()},A={a:r['groups']['monitor']['correct']for a,r in g.items()},B={a:r['groups']['confirmation']['correct']for a,r in g.items()},matched_training_phase_tokens=len(onset),phase_matches={str(i):dict(matched_extra=sum(k[-1]==i for k in extra),matched_extra_same_first_input=sum(k[-1]==i for k in exact_input),recovery_gains=sum(k[-1]==i and recovery(k,x)and not recovery(k,y)for k in extra),sham_gains=sum(k[-1]==i and recovery(k,y)and not recovery(k,x)for k in extra))for i in(0,1)},matched_actual_extra_dose=len(extra),matched_actual_extra_same_first_input=len(exact_input),matched_actual_extra_recovery_gains=sum(recovery(k,x)and not recovery(k,y)for k in extra),matched_actual_extra_sham_gains=sum(recovery(k,y)and not recovery(k,x)for k in extra),terminal_transitions={a+' -> '+b:compare_terminal(g[a],g[b])for a,b in (('full-stock','recovery'),('full-stock','sham'),('sham','recovery'))}))
 return dict(scope='conditional joint full-window actual train-only native source recovery across onset and continuation, terminal default stock, no HKB target',completed=len(rs),planned=len(SEEDS)*len(ARMS),physical_ticks=sum(r['physical_ticks']for r in rs),qualifications={arm:sum(r['qualified']for r in rs if r['arm']==arm)for arm in ARMS},arms=rs,pairs=pairs)
def main():
 p=argparse.ArgumentParser();p.add_argument('receipts',type=Path);a=p.parse_args();print(json.dumps(summarize(a.receipts),sort_keys=True,indent=2))
if __name__=='__main__':main()
