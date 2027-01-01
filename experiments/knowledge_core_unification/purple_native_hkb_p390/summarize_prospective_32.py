"""Fixed prospective 32-wave qualification aggregation, no response selection."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
SEEDS=(12623,12629,12637);ARMS=('start-common','hmt12-fallback')
def load(p):return json.loads(p.read_text())
def first_loss(r):
 ids=r['free_ids'];target=r['target'];eos=r['free_eos']
 if ids==target and eos:return 'correct_natural_eos'
 if not ids and not eos and r['finish']=='no_mesh_event':return 'no_native_event_at_onset'
 if ids==target and not eos and r['finish']=='no_mesh_event':return 'correct_content_missing_continuation_event'
 if not ids and eos:return 'premature_natural_eos'
 if ids==target and not eos:return 'correct_content_other_missing_eos'
 if ids!=target:return 'wrong_or_partial_content'
 return 'other'
def read_arm(root,arm,seed):
 p=root/f'prospective32-{arm}-{seed}.json';b=p.with_suffix('.B-sealed.json')
 if not p.exists() or not b.exists():return None
 q=load(p);bb=load(b)
 assert q['seed']==bb['seed']==seed and q['arm']==bb['arm']==arm and q['confirmation_sha']==hashlib.sha256(b.read_bytes()).hexdigest()
 assert len(q['waves'])==32 and [x['wave']for x in q['waves']]==list(range(1,33))
 assert q['training_ticks']==sum(x['ticks']for x in q['waves'])
 assert [x['wave']for x in q['panels']]==[16,32]==[x['wave']for x in bb['panels']]
 panels=[];ticks=0;allrows=[]
 for panel,bp in zip(q['panels'],bb['panels']):
  assert panel['pin']==bp['pin'];groups=dict(panel['groups'],confirmation=bp['rows']);assert set(groups)=={'old','monitor','confirmation'}
  stats={};rows={}
  for name,rs in groups.items():
   assert len(rs)==6 and len({r['source']for r in rs})==6
   for r in rs:
    assert (r['teacher'].get('available') is False or r['teacher']['candidate_count']==50257) and r['free_correct']==(r['free_ids']==r['target'] and r['free_eos'])
   n=sum(r['teacher']['physical_ticks']+r['free_physical_ticks']for r in rs);ticks+=n
   stats[name]=dict(correct=sum(r['free_correct']for r in rs),content_exact=sum(r['free_ids']==r['target']for r in rs),first_loss=Counter(first_loss(r)for r in rs),teacher_unavailable=sum(r['teacher'].get('available') is False for r in rs),teacher_event=sum(r['teacher'].get('event') is True for r in rs),teacher_answer_top1=sum(r['teacher'].get('top1') is True for r in rs),ticks=n)
   for r in rs:rows[(name,r['source'])]=r
  panels.append(dict(wave=panel['wave'],scores=stats,pin=panel['pin'],projector_sha=panel['projector_sha']))
  allrows.append(rows)
 assert ticks==q['evaluation_ticks'] and q['physical_ticks']==q['training_ticks']+ticks
 assert q['qualified']==(panels[-1]['scores']['old']['correct']==6 and panels[-1]['scores']['monitor']['correct']==6)
 a,b=allrows;assert a.keys()==b.keys()
 transitions={name:dict(retained=sum(a[k]['free_correct'] and b[k]['free_correct']for k in a if k[0]==name),lost=sum(a[k]['free_correct'] and not b[k]['free_correct']for k in a if k[0]==name),gained=sum(not a[k]['free_correct'] and b[k]['free_correct']for k in a if k[0]==name))for name in ('old','monitor','confirmation')}
 return dict(seed=seed,arm=arm,qualified=q['qualified'],runtime=q['runtime'],initial_pin=q['initial_pin'],training_ticks=q['training_ticks'],evaluation_ticks=ticks,physical_ticks=q['physical_ticks'],panels=panels,transitions=transitions),q,allrows
def summarize(root):
 out={};details={}
 for seed in SEEDS:
  for arm in ARMS:
   r=read_arm(root,arm,seed)
   if r is not None:out[seed,arm],*details[seed,arm]=r
 pairs=[]
 for seed in SEEDS:
  if not all((seed,a)in out for a in ARMS):continue
  x,y=(details[seed,a]for a in ARMS);q,rows=x;qq,rrows=y
  pairs.append(dict(seed=seed,initial_pin_exact=q['initial_pin']==qq['initial_pin'],training_receipts_exact=q['waves']==qq['waves'],first_training_receipt_difference=next((x['wave']for x,y in zip(q['waves'],qq['waves'])if x!=y),None),training_receipts_different=sum(x!=y for x,y in zip(q['waves'],qq['waves'])),training_totals={a['arm']:dict(ticks=a['training_ticks'],updates=sum(r['updates'] or 0 for r in a['waves']),eventless=sum(r['eventless'] or 0 for r in a['waves']))for a in (q,qq)},whole_panel_rows_exact=[sum(rs[k]==ts[k]for k in rs)for rs,ts in zip(rows,rrows)],correct_outputs_exact=[sum((rs[k]['free_ids'],rs[k]['free_eos'],rs[k]['finish'])==(ts[k]['free_ids'],ts[k]['free_eos'],ts[k]['finish'])for k in rs)for rs,ts in zip(rows,rrows)]))
 return dict(scope='prospective source-paired native qualification only, no owner selection among B',completed=len(out),planned=6,qualified=sum(r['qualified']for r in out.values()),qualified_seeds=len({r['seed']for r in out.values()if r['qualified']}),physical_ticks=sum(r['physical_ticks']for r in out.values()),arms=list(out.values()),paired=pairs)
def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();print(json.dumps(summarize(a.directory),indent=2,sort_keys=True))
if __name__=='__main__':main()
