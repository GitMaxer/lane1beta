"""Offline separate counterfactual source resonance analysis; never select winner."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
HA={'stock','hd256-quartz','hd512-quartz','flat-quartz','sham-quartz','hd256-onyx','hd512-onyx','flat-onyx','sham-onyx'}
LA={'stock','hd256-obsidian','hd512-obsidian','flat-obsidian','sham-obsidian'}
NA={'stock','hd256-refuse','hd512-refuse','flat-refuse'}
def traj(r):return(r['actual'],r['eos'],r['finish'],r['score_trace'],r['window_trace'],r['physical_ticks'])
def outcome(r):return(r['actual'],r['eos'],r['finish'])
def h(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def applied(r):return [a for a in r['applications']if a['status']=='counterfactual_probe']
def summarize(d):
 assert d['global_matrix_exact']and not d['source_authority']and not d['execution_permitted']
 rows=d['results'];assert d['physical_ticks']==sum(r['physical_ticks']for r in rows)
 if not d['initial_old_exact']:
  assert len(rows)==18 and not any(r['probe_applied']for r in rows)
  return dict(scope='initial old trace refusal, no alternative interventions',physical_ticks=d['physical_ticks'],initial_old_exact=False)
 assert len(rows)==142
 states={(x['phase'],x['width']):x for x in d['states']}
 assert set(states)=={(p,w)for p in ('alternatives','class_move','conflict')for w in (256,512)}
 by=defaultdict(dict);groups=defaultdict(list);score_count=0;probes=0;neg=0
 for r in rows:
  k=(r['phase'],r['group'],r['source']);assert r['arm']not in by[k];by[k][r['arm']]=r;groups[(r['phase'],r['group'],r['arm'])].append(r)
  assert not r['selected_authoritative']and not r['execution_permitted']
  assert r['correct']==(r['target']is not None and r['actual']==r['target']and r['eos'])
  assert all(s['count']==50257 for s in r['score_trace']);score_count+=len(r['score_trace'])
  if r['eos']:assert r['finish']=='learned_eos'and r['score_trace'][-1]['winner']==50256 and r['score_trace'][-1]['event']
  aa=applied(r);assert bool(aa)==r['probe_applied'];q=r['source_receipt']
  if r['arm']=='stock':assert q is None and not aa
  else:
   assert not q['source_authority']and not q['execution_permitted']
   w=512 if r['arm'].startswith('hd512')else 256;state=states[r['phase'],w]
   assert q['epoch']==state['epoch']and q['generation']==state['generation']and q['theta_sha']==state['theta_sha']
   if q['roster']:assert q['roster_sha']==h([q['epoch'],q['generation'],q['roster']])
   if aa:
    probes+=1;src=r['arm'].split('-',1)[1]
    c=next(x for x in q['alternatives']if x['source']==src);assert c['current_stable']and c['vector_sha']==d['source_prototypes'][str(w)][src]
    assert c['current_pins']==c['fit_pins']
    if r['group']=='high':assert q['status']=='separate_current_resonances'and q['selected']is None and q['selected_vector_sha']is None and {x['source']for x in q['alternatives']}=={'quartz','onyx'}
    elif r['group']=='low':assert q['status']=='unique_current_resonance'and q['selected']==c['id']
    else:raise ValueError('negative counterfactual source')
    for a in aa:
     assert a['candidate_id']==c['id']and a['candidate_source']==src and a['target_proof']==q['target_proof']and a['roster_sha']==q['roster_sha']and a['theta_sha']==q['theta_sha']and a['current_candidate_proof']==c['current_proof']and not a['selected_authoritative']and not a['execution_permitted']
   elif r['group']=='negative':
    expected='calibration_roster_changed' if r['phase']=='class_move'else 'calibration_roster_unresolved' if r['phase']=='conflict'else 'target_source_not_authorized'
    assert q['status']==expected and q['selected']is None and q['selected_vector_sha']is None
  if r['target']is None:neg+=1;assert not aa
 pair=Counter();high=[]
 for (p,g,s),rs in by.items():
  expected={'stock'}if g in ('old','A','B')else HA if g=='high'else LA if g=='low'else NA
  assert rs.keys()==expected
  if g in ('high','low'):
   for src in ('quartz','onyx')if g=='high'else ('obsidian',):
    x,y,f,c=(rs['hd256-'+src],rs['hd512-'+src],rs['flat-'+src],rs['sham-'+src])
    pair['alternative_hd_flat_pairs']+=1;pair['alternative_hd_flat_exact']+=traj(x)==traj(y)==traj(f)
    ap=[a['native_input']for a in applied(x)];bp=[a['native_input']for a in applied(c)]
    if ap or bp:
     pair['sham_rows']+=1;pair['sham_base_exact']+=len(ap)==len(bp)and all(a['base_sha']==b['base_sha']for a,b in zip(ap,bp))
     pair['sham_geometry_match']+=len(ap)==len(bp)and all(max(abs(a[j]-b[j])for j in ('input_norm','output_norm','angle_cos','chord'))<=1e-5 for a,b in zip(ap,bp))
     if x['physical_ticks']==c['physical_ticks']:
      pair['sham_matched_ticks']+=1;pair['probe_win_equal_ticks']+=x['correct']and not c['correct'];pair['sham_win_equal_ticks']+=c['correct']and not x['correct']
   if g=='high':
    x,y=rs['hd256-quartz'],rs['hd256-onyx'];a,b=applied(x),applied(y)
    assert a and b
    high.append(dict(source=s,subject=x['subject'],context=x['context'],form=x['form'],same_base=a[0]['native_input']['base_sha']==b[0]['native_input']['base_sha'],norms=(a[0]['native_input']['output_norm'],b[0]['native_input']['output_norm']),angles=(a[0]['native_input']['angle_cos'],b[0]['native_input']['angle_cos']),dose_matched=x['physical_ticks']==y['physical_ticks'],known_ticks=x['physical_ticks'],new_ticks=y['physical_ticks'],known_correct=x['correct'],new_correct=y['correct'],output_exact=outcome(x)==outcome(y),trajectory_exact=traj(x)==traj(y),score_trace_exact=x['score_trace']==y['score_trace']))
  elif g=='negative':
   for k in ('hd256-refuse','hd512-refuse','flat-refuse'):
    pair['no_authority_pairs']+=1;pair['no_authority_exact_stock']+=traj(rs[k])==traj(rs['stock'])
 initial={(r['group'],r['source']):r for r in rows if r['phase']=='initial'}
 final={(r['group'],r['source']):r for r in rows if r['phase']=='final'}
 assert initial.keys()==final.keys()and len(initial)==18
 retention=dict(initial_correct=sum(r['correct']for r in initial.values()),retained=sum(r['correct']and final[k]['correct']for k,r in initial.items()),exact_trace=sum(traj(r)==traj(final[k])for k,r in initial.items()))
 counts=[dict(phase=p,group=g,arm=a,n=len(rs),positive=sum(r['target']is not None for r in rs),correct=sum(r['correct']for r in rs),probe=sum(r['probe_applied']for r in rs),ticks=sum(r['physical_ticks']for r in rs))for(p,g,a),rs in sorted(groups.items())]
 proto=d['source_prototypes'];return dict(scope='separate counterfactual source probes, no authoritative selection',rows=len(rows),scores=score_count,physical_ticks=d['physical_ticks'],initial_old_exact=True,probe_rows=probes,negative_rows=neg,negative_native_outputs=sum(bool(r['actual'])for r in rows if r['target']is None),paired=dict(pair),high_comparison=high,retention=retention,counts=counts,known_new_prototype_different=all(x['quartz']!=x['onyx']for x in proto.values()))
def main():
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);a=p.parse_args();print(json.dumps(summarize(json.loads(a.input.read_text())),indent=2,sort_keys=True))
if __name__=='__main__':main()
