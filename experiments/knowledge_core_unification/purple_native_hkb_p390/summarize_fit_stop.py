"""Offline preregistered fit-only stopping cohort cost/qualification analysis."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
from .summarize_prospective_32 import first_loss
SEEDS=(12641,12643,12647);ARMS=('fixed32','fit-stop');CHECKS=(8,12,16,20,24,28,32)
def load(p):return json.loads(p.read_text())
def gate(rows):
 return len(rows)==4 and all(r['free_correct'] is True and r['free_ids']==r['target'] and r['free_eos']is True and r['free_physical_ticks']>0 and r['teacher'].get('candidate_count')==50257 and r['teacher'].get('event')is True and r['teacher'].get('top1')is True and r['teacher'].get('eos')is True and r['teacher'].get('physical_ticks',0)>0 for r in rows)
def stop(checks):
 streak=0
 for c in checks:
  streak=streak+1 if c['fit_gate']else 0
  if streak>=2:return c['wave']
 return 32
def ticks(rs):return sum(r['teacher']['physical_ticks']+r['free_physical_ticks']for r in rs)
def read(root,seed,arm):
 p=root/f'fitstop-{arm}-{seed}.json';b=p.with_suffix('.B-sealed.json')
 if not p.exists() or not b.exists():return None
 q=load(p);bb=load(b);assert q['seed']==bb['seed']==seed and q['arm']==bb['arm']==arm and hashlib.sha256(b.read_bytes()).hexdigest()==q['confirmation_sha']
 n=q['stop_wave'];assert n in CHECKS and [r['wave']for r in q['waves']]==list(range(1,n+1))
 assert [r['wave']for r in q['fit_checks']]==[i for i in CHECKS if i<=n]
 g=dict(q['groups'],confirmation=bb['rows']);assert set(g)=={'old','monitor','confirmation'}and all(len(rs)==6 for rs in g.values())
 assert len({r['source']for rs in g.values()for r in rs})==18
 fit_sources=[r['source']for r in g['old'][:4]]
 for c in q['fit_checks']:
  assert [r['source']for r in c['rows']]==fit_sources and c['fit_gate']==gate(c['rows']) and c['physical_ticks']==ticks(c['rows'])
 assert n==(32 if arm=='fixed32' else stop(q['fit_checks']))
 assert q['final_pin']==bb['pin'] and bb['wave']==n and q['fit_checks'][-1]['pin']==q['final_pin'] and q['fit_checks'][-1]['projector_sha']==q['projector_sha']
 for rs in g.values():
  for r in rs:
   assert r['free_correct']==(r['free_ids']==r['target']and r['free_eos'])
   assert r['teacher'].get('available')is False or r['teacher']['candidate_count']==50257
 assert q['training_ticks']==sum(x['ticks']for x in q['waves']) and q['fit_ticks']==sum(c['physical_ticks']for c in q['fit_checks']) and q['terminal_ticks']==sum(ticks(rs)for rs in g.values())
 assert q['physical_ticks']==q['training_ticks']+q['fit_ticks']+q['terminal_ticks']
 scores={k:dict(correct=sum(r['free_correct']for r in rs),content_exact=sum(r['free_ids']==r['target']for r in rs),first_loss=Counter(first_loss(r)for r in rs))for k,rs in g.items()}
 assert q['qualified']==(scores['old']['correct']==6 and scores['monitor']['correct']==6)
 return dict(seed=seed,arm=arm,qualified=q['qualified'],stop_wave=n,fit_gates=[(c['wave'],c['fit_gate'])for c in q['fit_checks']],training_ticks=q['training_ticks'],fit_ticks=q['fit_ticks'],terminal_ticks=q['terminal_ticks'],physical_ticks=q['physical_ticks'],scores=scores),q,g
def summarize(root):
 out={};detail={}
 for seed in SEEDS:
  for arm in ARMS:
   r=read(root,seed,arm)
   if r is not None:out[seed,arm],*detail[seed,arm]=r
 pairs=[]
 for seed in SEEDS:
  if not all((seed,a)in out for a in ARMS):continue
  x,y=(out[seed,a]for a in ARMS);qx,gx=detail[seed,'fixed32'];qy,gy=detail[seed,'fit-stop'];n=y['stop_wave'];k=len(qy['fit_checks'])
  xf=qx['fit_checks'][:k];yf=qy['fit_checks']
  assert [c['wave']for c in xf]==[c['wave']for c in yf]
  pairs.append(dict(seed=seed,initial_pin_exact=qx['initial_pin']==qy['initial_pin'],common_training_receipts_exact=qx['waves'][:n]==qy['waves'],common_fit_rows_exact=all(a['rows']==b['rows']for a,b in zip(xf,yf)),common_fit_state_pins_exact=all(a['pin']==b['pin']for a,b in zip(xf,yf)),common_fit_projector_exact=all(a['projector_sha']==b['projector_sha']for a,b in zip(xf,yf)),early_stop=n<32,training_ticks_saved=x['training_ticks']-y['training_ticks'],fit_ticks_saved=x['fit_ticks']-y['fit_ticks'],total_ticks_saved=x['physical_ticks']-y['physical_ticks'],total_tick_fraction_saved=(x['physical_ticks']-y['physical_ticks'])/x['physical_ticks'],qualified_fixed=x['qualified'],qualified_stop=y['qualified'],terminal_score_delta={g:y['scores'][g]['correct']-x['scores'][g]['correct']for g in x['scores']}))
 return dict(scope='prospective fit-only stop vs same-prefix fixed32; terminal dose differs on early stop',completed=len(out),planned=6,physical_ticks=sum(r['physical_ticks']for r in out.values()),qualified=sum(r['qualified']for r in out.values()),arms=list(out.values()),paired=pairs)
def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();print(json.dumps(summarize(a.directory),indent=2,sort_keys=True))
if __name__=='__main__':main()
