"""Explicit source relabel negative-control, compare prior identical physical onyx cue."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
AA={'stock','hd256-obsidian','hd512-obsidian','flat-obsidian','sham-obsidian','hd256-onyx','hd512-onyx','flat-onyx','sham-onyx'}
NA={'stock','hd256-refuse','hd512-refuse','flat-refuse'}
def traj(r):return(r['actual'],r['eos'],r['finish'],r['score_trace'],r['window_trace'],r['physical_ticks'])
def h(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def apps(r):return [a for a in r['applications']if a['status']=='counterfactual_probe']
def summarize(d,p):
 assert d['global_matrix_exact']and p['global_matrix_exact']and d['global_matrix_sha']==p['global_matrix_sha']and d['native_state_pin']==p['native_state_pin']
 assert not d['source_authority']and not d['execution_permitted']
 rows=d['results'];assert d['physical_ticks']==sum(r['physical_ticks']for r in rows)
 if not d['initial_old_exact']:
  assert len(rows)==18 and not any(r['probe_applied']for r in rows)
  return dict(scope='prior old trace refusal, no refit physical interventions',physical_ticks=d['physical_ticks'],initial_old_exact=False)
 assert len(rows)==80 and d['source_vectors_exact_after_refit']and d['source_vectors']==p['source_prototypes']and d['old_theta_hash']==p['theta_hash']and d['new_theta_hash']!=d['old_theta_hash']
 assert all(c['receipt']['status']=='source_and_memory_current'and not c['receipt']['execution_permitted']for c in d['changes'])
 states={(r['phase'],r['width']):r for r in d['states']}
 assert all(states['stale',w]['epoch']==states['refit',w]['epoch']and states['stale',w]['generation']==states['refit',w]['generation']for w in (256,512))
 by=defaultdict(dict);groups=defaultdict(list);scores=0
 for r in rows:
  k=(r['phase'],r['group'],r['source']);assert r['arm']not in by[k];by[k][r['arm']]=r;groups[(r['phase'],r['group'],r['arm'])].append(r)
  assert not r['selected_authoritative']and not r['execution_permitted']
  assert r['correct']==(r['target']is not None and r['actual']==r['target']and r['eos'])
  assert all(s['count']==50257 for s in r['score_trace']);scores+=len(r['score_trace'])
  if r['eos']:assert r['finish']=='learned_eos'and r['score_trace'][-1]['winner']==50256 and r['score_trace'][-1]['event']
  aa=apps(r);assert bool(aa)==r['probe_applied'];q=r['source_receipt']
  if r['arm']=='stock':assert q is None and not aa
  else:
   assert not q['source_authority']and not q['execution_permitted']and q['selected']is None and q['selected_vector_sha']is None
   w=512 if r['arm'].startswith('hd512')else 256;s=states[r['phase'],w]
   assert q['epoch']==s['epoch']and q['generation']==s['generation']and q['theta_sha']==s['theta_sha']
   assert q['roster_sha']==h([q['epoch'],q['generation'],q['roster']])
   if r['phase']=='stale':assert q['status']=='calibration_roster_changed'and not aa
   else:
    assert q['status']=='separate_current_resonances'and q['value']=='low'and {x['source']for x in q['alternatives']}=={'obsidian','onyx'}and aa
    src=r['arm'].split('-',1)[1];c=next(a for a in q['alternatives']if a['source']==src)
    assert c['current_stable']and c['vector_sha']==d['source_vectors'][str(w)][src]and c['current_pins']==c['fit_pins']
    for a in aa:assert a['candidate_id']==c['id']and a['candidate_source']==src and a['target_proof']==q['target_proof']and a['roster_sha']==q['roster_sha']and a['theta_sha']==q['theta_sha']and not a['selected_authoritative']and not a['execution_permitted']
 pair=Counter();prior_cmp=[];current=[]
 prior={(r['source'],r['arm']):r for r in p['results']if r['phase']=='alternatives'and r['group']=='high'and r['subject']=='amber'and r['context']=='visible'and r['arm'].endswith('-onyx')}
 for (phase,g,s),rs in by.items():
  expected={'stock'}if g in ('old','A','B')else NA if phase=='stale'else AA
  assert rs.keys()==expected
  if phase=='stale':
   for k in ('hd256-refuse','hd512-refuse','flat-refuse'):
    pair['stale_no_cue_pairs']+=1;pair['stale_exact_stock']+=traj(rs['stock'])==traj(rs[k])
  elif phase=='refit':
   for src in ('obsidian','onyx'):
    x,y,f,c=(rs['hd256-'+src],rs['hd512-'+src],rs['flat-'+src],rs['sham-'+src])
    pair['hd_flat_pairs']+=1;pair['hd_flat_exact']+=traj(x)==traj(y)==traj(f)
    ap,bp=apps(x),apps(c);assert ap and bp
    a,b=ap[0]['native_input'],bp[0]['native_input']
    pair['sham_rows']+=1;pair['sham_base_exact']+=a['base_sha']==b['base_sha']
    pair['sham_geometry_match']+=max(abs(a[j]-b[j])for j in ('input_norm','output_norm','angle_cos','chord'))<=1e-5
    if x['physical_ticks']==c['physical_ticks']:
     pair['sham_matched_ticks']+=1;pair['probe_win_equal_ticks']+=x['correct']and not c['correct'];pair['sham_win_equal_ticks']+=c['correct']and not x['correct']
   x,y=rs['hd256-obsidian'],rs['hd256-onyx'];a,b=apps(x)[0]['native_input'],apps(y)[0]['native_input']
   current.append(dict(source=s,context=x['context'],form=x['form'],same_base=a['base_sha']==b['base_sha'],dose_matched=x['physical_ticks']==y['physical_ticks'],obsidian_correct=x['correct'],onyx_correct=y['correct'],obsidian_actual=x['actual'],onyx_actual=y['actual']))
   if x['context']=='visible':
    for k in ('hd256-onyx','hd512-onyx','flat-onyx','sham-onyx'):
     old=prior[s,k];new=rs[k]
     prior_cmp.append(dict(source=s,form=new['form'],arm=k,source_class_changed=old['source_receipt']['value']=='high'and new['source_receipt']['value']=='low',target_changed=old['target']!=new['target'],source_vectors_known_same=True,input_exact=apps(old)[0]['native_input']==apps(new)[0]['native_input'],trajectory_exact=traj(old)==traj(new),score_exact=old['score_trace']==new['score_trace'],old_correct=old['correct'],new_correct=new['correct'],actual_unchanged=old['actual']==new['actual'],old_ticks=old['physical_ticks'],new_ticks=new['physical_ticks']))
 initial={(r['group'],r['source']):r for r in rows if r['phase']=='initial'}
 final={(r['group'],r['source']):r for r in rows if r['phase']=='final'}
 assert initial.keys()==final.keys()and len(initial)==18
 retention=dict(initial_correct=sum(r['correct']for r in initial.values()),retained=sum(r['correct']and final[k]['correct']for k,r in initial.items()),exact_trace=sum(traj(r)==traj(final[k])for k,r in initial.items()))
 counts=[dict(phase=p,group=g,arm=a,n=len(rs),positive=sum(r['target']is not None for r in rs),correct=sum(r['correct']for r in rs),probe=sum(r['probe_applied']for r in rs),ticks=sum(r['physical_ticks']for r in rs))for(p,g,a),rs in sorted(groups.items())]
 return dict(scope='explicit class refit counterfactual, no automatic physical semantic grounding',initial_old_exact=True,rows=len(rows),scores=scores,physical_ticks=d['physical_ticks'],source_vectors_exact_after_refit=True,prior_onyx_comparison=prior_cmp,current_separate_probes=current,paired=dict(pair),retention=retention,counts=counts)
def main():
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('prior',type=Path);a=p.parse_args()
 d=json.loads(a.input.read_text());prior=json.loads(a.prior.read_text());assert hashlib.sha256(a.prior.read_bytes()).hexdigest()==d['prior_alternative_sha']
 print(json.dumps(summarize(d,prior),indent=2,sort_keys=True))
if __name__=='__main__':main()
