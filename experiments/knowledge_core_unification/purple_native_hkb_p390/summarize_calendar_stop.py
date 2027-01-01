"""Fresh paired preassigned shorter calendar versus fit-only stopping."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
from .calendar_stop import SEEDS,ARMS,CALENDAR,CHECKS,fit_gate,stop_at
from .summarize_prospective_32 import first_loss
def read(root,seed,arm):
 p=root/f'calendar-stop-{arm}-{seed}.json';b=p.with_suffix('.B-sealed.json')
 if not p.is_file():return None
 q=json.loads(p.read_text());confirm=json.loads(b.read_text());assert hashlib.sha256(b.read_bytes()).hexdigest()==q['confirmation_sha']and q['final_pin']==confirm['pin']
 assert q['seed']==confirm['seed']==seed and q['arm']==confirm['arm']==arm and q['calendar_wave']==CALENDAR[seed]
 n=q['stop_wave'];assert n==confirm['wave']and n==len(q['waves'])and [c['wave']for c in q['fit_checks']]==[i for i in CHECKS if i<=n]and all(c['fit_gate']==fit_gate(c['rows'])for c in q['fit_checks'])
 assert n==(CALENDAR[seed]if arm=='calendar'else stop_at([(c['wave'],c['fit_gate'])for c in q['fit_checks']]))
 g=dict(q['groups'],confirmation=confirm['rows']);score={k:sum(r['free_correct']for r in v)for k,v in g.items()}
 assert q['qualified']==(score['old']==score['monitor']==6)
 assert q['physical_ticks']==q['training_ticks']+q['fit_ticks']+q['terminal_ticks']
 return q,dict(seed=seed,arm=arm,qualified=q['qualified'],calendar_wave=CALENDAR[seed],stop_wave=n,physical_ticks=q['physical_ticks'],training_ticks=q['training_ticks'],fit_ticks=q['fit_ticks'],terminal_ticks=q['terminal_ticks'],scores=score,first_loss={k:Counter(first_loss(r)for r in v)for k,v in g.items()},fit_gates=[(c['wave'],c['fit_gate'])for c in q['fit_checks']])
def summarize(root):
 entries={(s,a):r for s in SEEDS for a in ARMS if (r:=read(root,s,a))is not None};pairs=[]
 for seed in SEEDS:
  if not all((seed,a)in entries for a in ARMS):continue
  q,x=entries[seed,'calendar'];r,y=entries[seed,'fit-stop'];n=min(q['stop_wave'],r['stop_wave'])
  fit1={c['wave']:c for c in q['fit_checks']};fit2={c['wave']:c for c in r['fit_checks']};common=fit1.keys()&fit2.keys()
  pairs.append(dict(seed=seed,calendar=CALENDAR[seed],fit_stop=r['stop_wave'],initial_pin_exact=q['initial_pin']==r['initial_pin'],training_prefix_exact=q['waves'][:n]==r['waves'][:n],common_checks=len(common),common_fit_rows_exact=sum(fit1[i]['rows']==fit2[i]['rows']for i in common),common_projector_exact=sum(fit1[i]['projector_sha']==fit2[i]['projector_sha']for i in common),common_raw_state_pin_exact=sum(fit1[i]['pin']==fit2[i]['pin']for i in common),qualification={a:v['qualified']for a,v in [('calendar',x),('fit-stop',y)]},physical_ticks={a:v['physical_ticks']for a,v in [('calendar',x),('fit-stop',y)]}))
 rows=[v for q,v in entries.values()]
 return dict(scope='fresh paired shorter-calendar control, no HKB target',completed=len(rows),planned=len(SEEDS)*len(ARMS),physical_ticks=sum(v['physical_ticks']for v in rows),qualifications={a:sum(v['qualified']for v in rows if v['arm']==a)for a in ARMS},arms=rows,pairs=pairs)
def main():
 p=argparse.ArgumentParser();p.add_argument('receipts',type=Path);a=p.parse_args();print(json.dumps(summarize(a.receipts),sort_keys=True,indent=2))
if __name__=='__main__':main()
