"""Offline composition native receipts and exact executed-dose analysis."""
import argparse,json,math,hashlib
from pathlib import Path
from collections import Counter,defaultdict

PHASE_ROWS={'initial':78,'acquire':108,'revise':108,'conflict':66}
ARMS={'stock','hd256','hd512','flat','frozen','sham'}
def key(r):return(r['phase'],r['group'],r['source'],r['alias_hops'],r['uncertain'])
def traj(r):return(r['actual'],r['eos'],r['finish'],r['score_trace'],r['window_trace'],r['physical_ticks'])
def outcome(r):return(r['actual'],r['eos'],r['finish'])
def shaj(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def applied(r):return [a for a in r['applications']if a['status']=='applied']

def summarize(d):
 assert d['global_matrix_exact'] and not d['source_authority'] and not d['execution_permitted']
 rows=d['results'];assert d['physical_ticks']==sum(r['physical_ticks']for r in rows)
 if not d['initial_old_exact']:
  assert len(rows)==18 and not any(r['cue_applied']for r in rows)
  return dict(scope='initial prior native old trace refusal; no composition interventions',physical_ticks=d['physical_ticks'],initial_old_exact=False)
 assert Counter(r['phase']for r in rows)==PHASE_ROWS
 states={(x['phase'],x['width']):x for x in d['memory_states']}
 assert set(states)=={(p,w)for p in ('initial','acquire','revise_revoke','conflict')for w in (256,512)}
 by=defaultdict(dict);groups=defaultdict(list);proofs_complete=0;score_count=0;authorized=0;negrows=0
 for r in rows:
  k=key(r);assert r['arm']not in by[k];by[k][r['arm']]=r;groups[(r['phase'],r['group'],r['arm'])].append(r)
  assert r['correct']==(r['target']is not None and r['actual']==r['target']and r['eos'])
  assert r['content_exact']==(r['target']is not None and r['actual']==r['target'])
  assert all(s['count']==50257 for s in r['score_trace']);score_count+=len(r['score_trace'])
  if r['eos']:assert r['finish']=='learned_eos' and r['score_trace'][-1]['winner']==50256 and r['score_trace'][-1]['event']
  a=applied(r);assert bool(a)==r['cue_applied'];q=r['source_receipt']
  if r['arm']=='stock':assert q is None and not a
  else:
   assert q is not None and not q['source_authority'] and not q['execution_permitted']
   assert (q['value']is not None)==bool(q['vector_sha'])==bool(a)
   phase='initial' if r['arm']=='frozen' else 'revise_revoke' if r['phase']=='revise' else r['phase'];w=512 if r['arm']=='hd512' else 256;state=states[phase,w]
   assert q['epoch']==state['epoch'] and q['generation']==state['generation'] and q['theta_sha']==state['theta_sha']
   if a:
    authorized+=1
    assert q['status']=='composed_candidate_geometry_cue' and r['target']is not None and q['proof'] and q['value']in('low','high')
    dag=q['dag'];assert dag['status']=='complete' and not dag['source_authority'] and not dag['execution_permitted'] and dag['epoch']==q['epoch']
    o=dag['outcomes'][0];assert o['status']=='composed_candidate' and len(o['complete'])==1 and not o['failures'] and o['selected']=='sensor'
    branch=o['complete'][0];assert branch['endpoints']==q['ordered_endpoints'] and len(branch['edges'])==r['alias_hops']+1
    ed={e['id']:e for e in dag['edges']};assert set(branch['edges'])==set(ed)
    assert len(q['fields'])==len(branch['edges'])
    for i,(f,k)in enumerate(zip(q['fields'],branch['edges'])):
     e=ed[k];assert f['edge']==k and f['source']==branch['endpoints'][i] and f['target']==branch['endpoints'][i+1] and f['pins']==e['pins']
     assert e['target']==f['target'] and e['key'][4]== 'agent' and e['key'][5]==f['source'] and e['key'][6]=='patient'
     assert e['key'][1]==r['context'] and e['key'][3]==f['predicate']
     if r['arm']=='flat':assert f['geometry']=='exact_flat_field' and f['proof']is None
     else:assert f['geometry']=='recovered' and f['proof']
    assert q['calibration_proofs'] and q['proof']==shaj([q['request_sha'],shaj(dag),q['fields'],q['fields'][-1]['proof'],q['theta_sha'],q['calibration_proofs']])
    for x in a:
     assert x['composed_proof']==q['proof'] and x['source_request_sha']==q['request_sha'] and x['theta_sha']==q['theta_sha'] and not x['source_authority'] and not x['execution_permitted']
    proofs_complete+=1
   elif q['status']=='dag_ambiguous':
    dag=q['dag'];o=dag['outcomes'][0];assert len(o['complete'])==3 and o['selected']is None and all(x['endpoints'][-1]=='sensor'for x in o['complete'])
  if r['target']is None:negrows+=1;assert not a
 pair=Counter()
 for k,rs in by.items():
  assert set(rs)==({'stock'} if k[1]in ('old','A','B')else ARMS)
  if {'hd256','hd512','flat'}<=rs.keys():
   a,b,c=(rs[k]for k in ('hd256','hd512','flat'));pair['hd_flat_pairs']+=1
   pair['hd_flat_exact_trajectory']+=traj(a)==traj(b)==traj(c);pair['hd_flat_exact_output']+=outcome(a)==outcome(b)==outcome(c)
   pair['hd_flat_vector_exact']+=a['source_receipt']['vector_sha']==b['source_receipt']['vector_sha']==c['source_receipt']['vector_sha']
   pair['hd_flat_authority_exact']+=a['source_receipt']['value']==b['source_receipt']['value']==c['source_receipt']['value']
   pair['stock_frozen_pairs']+=1;pair['stock_frozen_exact']+=traj(rs['stock'])==traj(rs['frozen'])
   x,y=rs['hd256'],rs['sham'];ap=[a['native_input']for a in applied(x)];bp=[a['native_input']for a in applied(y)]
   if ap or bp:
    pair['sham_rows']+=1
    pair['sham_base_exact']+=len(ap)==len(bp) and all(a['base_sha']==b['base_sha']for a,b in zip(ap,bp))
    pair['sham_geometry_match']+=len(ap)==len(bp) and all(max(abs(a[j]-b[j])for j in ('input_norm','output_norm','angle_cos','chord'))<=1e-5 for a,b in zip(ap,bp))
    if x['physical_ticks']==y['physical_ticks']:
     pair['sham_matched_ticks']+=1;pair['hd_win_equal_ticks']+=x['correct']and not y['correct'];pair['sham_win_equal_ticks']+=y['correct']and not x['correct']
   for arm in ('hd256','hd512','flat','sham'):
    r=rs[arm]
    if r['source_receipt']['value']is None:
     pair['no_authority_pairs']+=1;pair['no_authority_exact_stock']+=traj(r)==traj(rs['stock'])
 old={}
 for r in rows:
  if r['group']in ('old','A','B'):old.setdefault(r['phase'],{})[(r['group'],r['source'])]=r
 retention={}
 for phase,rs in old.items():
  assert rs.keys()==old['initial'].keys()
  retention[phase]=dict(rows=len(rs),correct=sum(r['correct']for r in rs.values()),retained=sum(old['initial'][k]['correct']and r['correct']for k,r in rs.items()),exact_trace=sum(traj(old['initial'][k])==traj(r)for k,r in rs.items()))
 revisions={}
 for arm in ARMS:
  rr={p:{(r['subject'],r['context'],r['form'],r['alias_hops']):r for r in groups[p,'new',arm]}for p in ('acquire','revise','conflict')}
  dependent=[k for k in rr['acquire'] if k[0]in('cobalt','silver')and k[1]=='visible']
  unaffected=[k for k in rr['acquire']if(k[0],k[1])in(('cobalt','infrared'),('indigo','visible'))]
  revisions[arm]=dict(dependent_rows=len(dependent),dependent_correct_before=sum(rr['acquire'][k]['correct']for k in dependent),dependent_correct_after=sum(rr['revise'][k]['correct']for k in dependent),dependent_output_changed=sum(rr['acquire'][k]['actual']!=rr['revise'][k]['actual']for k in dependent),conflict_cues=sum(rr['conflict'][k]['cue_applied']for k in dependent),unaffected_rows=len(unaffected),unaffected_exact_revise=sum(traj(rr['acquire'][k])==traj(rr['revise'][k])for k in unaffected),unaffected_exact_conflict=sum(traj(rr['acquire'][k])==traj(rr['conflict'][k])for k in unaffected))
 counts=[dict(phase=p,group=g,arm=a,n=len(rs),valid=sum(r['target']is not None for r in rs),correct=sum(r['correct']for r in rs),cue=sum(r['cue_applied']for r in rs),content=sum(r['content_exact']for r in rs),ticks=sum(r['physical_ticks']for r in rs))for(p,g,a),rs in sorted(groups.items())]
 return dict(scope='actual native composed source read proposal only, not new observed fact or action',initial_old_exact=True,rows=len(rows),scores=score_count,physical_ticks=d['physical_ticks'],authorized_cue_rows=authorized,proof_complete_cue_rows=proofs_complete,negative_rows=negrows,negative_native_outputs=sum(bool(r['actual'])for r in rows if r['target']is None),paired=dict(pair),retention=retention,revision=revisions,counts=counts)
def main():
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);a=p.parse_args();print(json.dumps(summarize(json.loads(a.input.read_text())),indent=2,sort_keys=True))
if __name__=='__main__':main()
