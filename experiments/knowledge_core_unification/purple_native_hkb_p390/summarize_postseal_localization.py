"""Aggregate exposed localization without reclassifying original qualification."""
import argparse,json
from pathlib import Path
from collections import Counter

def summarize(d):
 assert d['qualification'] is False
 assert d['physical_ticks']==sum(a['physical_ticks']for a in d['arms'])
 results={};controls={};counts={}
 for a in d['arms']:
  arm=a['arm'];assert a['global_cortical_W_exact'] and sum(r['physical_ticks']for r in a['results'])==a['physical_ticks']
  assert len(a['results'])==18
  for r in a['results']:
   assert all(s['count']==50257 for s in r['score_trace'])
   assert r['correct']==(r['actual']==r['expected'] and r['eos'])
  results[arm]={(r['group'],r['source']):r for r in a['results']}
  assert len(results[arm])==18
  if arm.startswith('cont2'):
   assert all(p['position']>0 for p in a['pulses'])
   assert all(p['cap']==0 for p in a['positions'] if p['position']==0)
  counts[arm]={g:dict(correct=sum(r['correct']for r in a['results']if r['group']==g),content=sum(r['content_exact']for r in a['results']if r['group']==g),finish=Counter(r['finish']for r in a['results']if r['group']==g),ticks=sum(r['physical_ticks']for r in a['results']if r['group']==g))for g in ('old','monitor','confirmation')}
  counts[arm]['recovery_pulses']=len(a['pulses'])
  counts[arm]['positions_recovered']=Counter(p['position']for p in a['pulses'])
  if arm!='stock':
   assert results[arm].keys()==results['stock'].keys()
   controls[arm]=dict(stock_correct_retained=sum(x['correct']and results[arm][k]['correct']for k,x in results['stock'].items()),stock_correct_lost=sum(x['correct']and not results[arm][k]['correct']for k,x in results['stock'].items()),stock_first_input_exact=sum(bool(x['window_trace'])and bool(results[arm][k]['window_trace'])and x['window_trace'][0]['input_sha']==results[arm][k]['window_trace'][0]['input_sha']for k,x in results['stock'].items()),stock_first_window_exact=sum(x['window_trace'][:1]==results[arm][k]['window_trace'][:1]for k,x in results['stock'].items()),stock_first_score_exact=sum(x['score_trace'][:1]==results[arm][k]['score_trace'][:1]for k,x in results['stock'].items()),stock_trajectory_exact=sum((x['actual'],x['eos'],x['finish'],x['score_trace'],x['window_trace'],x['physical_ticks'])==(results[arm][k]['actual'],results[arm][k]['eos'],results[arm][k]['finish'],results[arm][k]['score_trace'],results[arm][k]['window_trace'],results[arm][k]['physical_ticks'])for k,x in results['stock'].items()))
 if d['stock_exact']:
  assert set(results)=={'stock','cap2','cap2-sham','cont2','cont2-sham'}
  for a,b in [('cap2','cap2-sham'),('cont2','cont2-sham')]:
   pairs=[(x,results[b][k])for k,x in results[a].items()];eq=[(x,y)for x,y in pairs if x['physical_ticks']==y['physical_ticks']]
   controls[f'{a}_vs_sham']=dict(rows=len(pairs),matched_total_ticks=len(eq),matched_wins=sum(x['correct']and not y['correct']for x,y in eq),matched_reverse=sum(y['correct']and not x['correct']for x,y in eq),unmatched=len(pairs)-len(eq),first_input_exact=sum(x['window_trace'][:1] and y['window_trace'][:1] and x['window_trace'][0]['input_sha']==y['window_trace'][0]['input_sha']for x,y in pairs))
  # Continuation-only must leave physical onset identical; any failed control
  # is a negative diagnostic, never silently reported as onset-invariant.
  controls['continuation_onset_exact']=all(controls[a]['stock_first_input_exact']==controls[a]['stock_first_window_exact']==controls[a]['stock_first_score_exact']==18 for a in ('cont2','cont2-sham'))
 return dict(scope='exposed diagnostic only',seed=d['seed'],birth_arm=d['birth_arm'],stock_exact=d['stock_exact'],qualification=False,physical_ticks=d['physical_ticks'],counts=counts,controls=controls)
def main():
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);a=p.parse_args();print(json.dumps(summarize(json.loads(a.input.read_text())),indent=2,sort_keys=True))
if __name__=='__main__':main()
