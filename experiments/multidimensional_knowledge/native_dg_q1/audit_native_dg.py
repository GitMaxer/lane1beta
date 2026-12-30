"""Independent raw receipt audit and measured geometry comparison; no native rerun."""
import argparse,base64,hashlib,json,math,collections
from pathlib import Path
import numpy as np
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(x):
 b=base64.b64decode(x['b64'],validate=True);assert sha(b)==x['sha256']
 a=np.frombuffer(b,dtype=np.float32).reshape(x['shape']);assert x['dtype']=='torch.float32' and np.all(np.isfinite(a));return a
def cos(a,b):
 a=a.ravel().astype(float);b=b.ravel().astype(float);return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))) if np.linalg.norm(a)*np.linalg.norm(b)>0 else None
def run(path,summary):
 raw=path.read_bytes();s=json.loads(summary.read_text());assert sha(raw)==s['raw_sha256']
 rows=[json.loads(l)for l in raw.splitlines()];term=rows[-1];assert term['status']=='PASS' and term['rows_before_terminal']==len(rows)-1 and term['mode_count']==12
 actual={};fits={};ends={};decoded=0;topchecks=0;project_checks=0
 for row in rows:
  if row['stage']=='mode_terminal':ends[(row['seed'],row['device'],row['mode'])]=row
  if row['stage']=='fit':
   for k in ('table','negative'):
    assert sha(json.dumps({int(i):v for i,v in row[k].items()},sort_keys=True,separators=(',',':'),allow_nan=False).encode())==row[k+'_sha']
   fits[(row['seed'],row['device'],row['mode'])]=row
  if 'actual' not in row:continue
  a=row['actual'];v={k:decode(a[k]) for k in ('raw','ec','drive','projection')};decoded+=4
  score=v['drive'].ravel();assert score.shape==(256,)
  inds=np.argsort(-score,kind='stable')
  assert len(set(a['dg']))==5 and set(inds[:5])==set(a['dg'])
  assert abs(float(score[inds[4]]-score[inds[5]])-a['margin5_6'])<=1e-7
  assert np.count_nonzero(v['raw'])==5;topchecks+=1
  if row['stage']=='eval':
   v['counterfactual']=decode(row['corrected_counterfactual_native_projection']);decoded+=1
  key=(row['seed'],row['device'],row['mode'],row['stage'],row['id'],row.get('kind',''))
  assert key not in actual;actual[key]=(row,v)
 counts=collections.defaultdict(lambda:[0]*7);geom=collections.defaultdict(list);pair=collections.defaultdict(lambda:[0,0.,0.])
 for key,(row,v)in actual.items():
  seed,dev,mode,stage,ident,kind=key
  if dev=='cuda':
   ref=(seed,'cpu',mode,stage,ident,kind);assert ref in actual
   c,cv=actual[ref];assert np.array_equal(v['raw'],cv['raw'])
   d=pair[seed,mode];d[0]+=int(row['actual']['dg']==c['actual']['dg']);d[1]=max(d[1],float(np.max(np.abs(v['projection']-cv['projection']))));d[2]=max(d[2],float(np.max(np.abs(v['ec']-cv['ec']))))
  if stage!='eval':continue
  clean=(seed,dev,mode,'eval_clean',ident,'');c,cv=actual[clean]
  target=tuple(c['actual']['dg']);assert list(target)==row['actual_clean_dg']
  dt=float(np.linalg.norm(v['projection']-cv['projection']));ct=float(np.linalg.norm(v['counterfactual']-cv['projection']))
  assert abs(dt-row['direct_projection_l2'])<1e-6 and abs(ct-row['corrected_projection_l2'])<1e-6;project_checks+=1
  if tuple(row['corrected_dg'])==target:assert np.array_equal(v['counterfactual'],cv['projection'])
  if tuple(row['actual']['dg'])==target:assert np.array_equal(v['projection'],cv['projection'])
  for label,pred in [('direct',row['actual']['dg']),('corrected',row['corrected_dg']),('shuffled',row['shuffled_dg'])]:
   g=row['group'];winner=row[label+'_identity'];cct=counts[seed,dev,mode,g,kind,label]
   eq=tuple(pred)==target;hit=winner['winner']==ident;accept=winner['accept']
   cct[0]+=1;cct[1]+=int(eq);cct[2]+=len(set(pred)&set(target));cct[3]+=int(hit);cct[4]+=int(accept and hit);cct[5]+=int(accept and g=='held');cct[6]+=int(eq and g=='held' and not accept)
  if dev=='cpu':
   geom[seed,mode,row['group']].append((cos(v['raw'],cv['raw']),cos(v['ec'],cv['ec']),len(set(row['actual']['dg'])&set(target)),len(set(row['corrected_dg'])&set(target)),dt,ct))
 for (seed,dev,mode),m in ends.items():
  assert m['component_exact']
  for k,v in m['counts'].items():assert counts[(seed,dev,mode,*k.split('|'))]==v
  assert m==next(y for y in s['modes']if (y['seed'],y['device'],y['mode'])==(seed,dev,mode))
 for (seed,mode),x in pair.items():
  assert ends[seed,'cuda',mode]['paired_cpu_summary']['dg_equal']==x[0]==512
  assert abs(ends[seed,'cuda',mode]['paired_cpu_summary']['max_projection_abs']-x[1])<1e-8
 out={'raw_sha256':sha(raw),'rows':len(rows),'actual_response_receipts':len(actual),'decoded_tensor_sha_verified':decoded,'native_top5_mirror_checks':topchecks,'projection_clean_target_checks':project_checks,'mode_count_exact':len(ends),
 'cpu_gpu':{f'{seed}|{mode}':{'dg_equal':x[0],'max_projection_abs':x[1],'max_ec_abs':x[2]}for (seed,mode),x in pair.items()},
 'geom':{f'{seed}|{mode}|{g}':{'n':len(x),'raw_cos_mean':float(np.mean(x,axis=0)[0]),'ec_cos_mean':float(np.mean(x,axis=0)[1]),'direct_DG_overlap_mean':float(np.mean(x,axis=0)[2]),'corrected_DG_overlap_mean':float(np.mean(x,axis=0)[3]),'direct_CA3_L2_mean':float(np.mean(x,axis=0)[4]),'corrected_CA3_L2_mean':float(np.mean(x,axis=0)[5])}for (seed,mode,g),x in geom.items()}}
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('summary',type=Path);a=p.parse_args();print(json.dumps(run(a.raw,a.summary),sort_keys=True,indent=2))
