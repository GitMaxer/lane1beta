"""Independent aggregate/coordinate checks over only our synthetic raw receipts."""
import argparse,json,math
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import numpy as np

def occurrence(path):
 out=[]
 for r in json.loads(path.read_text())['rows']:
  x=r['raw'];anchors={i:np.asarray(v,dtype=float)for i,v in x['anchor_codes'].items()};source=defaultdict(list)
  for z in x['source_rows']:
   if z['operation']=='append':source[z['scope'],z['occurrence']].append(z)
  full=defaultdict(set);n=0
  for z in x['records']:
   rows=source[z['scope'],z['event']];assert len({a['group']for a in rows})>=2 and all([i for k,i in a['roles']]==z['anchors']for a in rows);u=[anchors[i]/np.linalg.norm(anchors[i])for i in z['anchors']];code=tuple(math.floor(float(np.clip(np.dot(u[i],u[j]),-1,1))/.025+.5+1e-10)for i,j in combinations(range(len(u)),2));assert code==tuple(z['code']);n+=1;full[z['scope'],code].add(z['event'])
  lookup={(z['scope'],z['event']):tuple(z['code'])for z in x['records']};p=x['predictions'];assert all(set(z['matches'])==full[z['scope'],lookup[z['scope'],z['event']]]for z in p)
  for k in ('sparse','dense','naive'):assert abs(np.mean([(z[k]-z['target'])**2 for z in p])-r['MSE'][k])<1e-12
  out.append(dict(seed=r['seed'],independent_scalar_gram=n,exact_candidate_oracle=len(p),retraction_rows=sum(a['operation']=='retract'for a in x['source_rows'])))
 return out

def revision(path):
 out=[]
 for r in json.loads(path.read_text())['rows']:
  x=r['raw'];record={z['event_id']:z for z in x['measurements']};assert len(record)==len(x['measurements']);active={};by=defaultdict(set);groups=defaultdict(lambda:defaultdict(int));counter={'conflict':0,'leak':0};revisions=0
  for e in x['measurement_mutations']:
   event=e['event'];z=record[event];key=(z['category'],z['context'],z['partner']);g=z['group'];st=z['stage']
   if e['action']=='add':
    assert event not in active;active[event]=z;by[key].add(event);groups[g][st]+=1
    if event.endswith(':conflict'):
     assert len({active[i]['value']for i in by[key]})>1;counter['conflict']+=1
    if event.endswith(':leak'):
     assert len([k for k,v in groups[g].items()if v])>1;counter['leak']+=1
   elif e['action']=='revoke':
    assert active.pop(event)==z;by[key].remove(event);groups[g][st]-=1
   else:raise AssertionError('unknown mutation')
  b={tuple(k):v for k,v in x['base_results']};a={tuple(k):v for k,v in x['new_results']};assert all(b[k]==a[k]for k in b if k[0]<24);assert all(b[k]['status']=='UNKNOWN'for k in b if k[0]>=24)
  for v in r['revisions']:
   key=tuple(v['coordinate']);assert all(i not in active for i in v['old_measurement_ids']);assert len({active[i]['group']for i in by[key]})>=2 and {active[i]['value']for i in by[key]}=={v['new_value']};assert v['oracle_max_delta']<1e-10;revisions+=1
  assert counter['conflict']==counter['leak']==bool(r['counterexample']);out.append(dict(seed=r['seed'],mutation_events=len(x['measurement_mutations']),counterexample_controls=counter,corrected_coordinates=revisions,old_exact_queries=sum(k[0]<24 for k in b),fresh_cue_receipts=len(x['cue_receipts'])))
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('revision',type=Path);p.add_argument('occurrence',type=Path);p.add_argument('out',type=Path);a=p.parse_args();z=dict(revision=revision(a.revision),occurrence=occurrence(a.occurrence));a.out.write_text(json.dumps(z,indent=2)+'\n');print(json.dumps(z,indent=2))
