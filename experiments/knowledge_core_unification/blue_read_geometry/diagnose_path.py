"""Actual eventful native first-content read geometry; fixed detached NN probe."""
import argparse,base64,gzip,hashlib,json,math,statistics
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def unpack(t):
 b=base64.b64decode(t['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(t['dtype']))
 req(sha(b)==t['sha256'] and a.size==math.prod(t['shape']) and np.isfinite(a).all(),'actual read tensor integrity');return a.copy()
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open())as f:return [json.loads(l)for l in f]
def observation(z):
 r=z['ranks'][0];d=next(e for e in z['events']if e['stage']=='decoder_component'and e['pos']==0)
 x=unpack(d['read']);req(x.size==516 and len(d['prefix'])==0,'actual first native decoder input')
 if r['eventful']:req(float(np.linalg.norm(x))>0 and r['native_linear_max_abs_error']<=2e-6,'actual decoder input available')
 return {'key':z['key'],'tag':z['tag'],'split':z['split'],'target':z['expected'][0],'eventful':r['eventful'],'winner':r.get('winner'),'rank':r.get('rank'),'margin':r.get('margin'),'exact':z['exact'],'read':x,'read_sha':d['read']['sha256'],'feature_sha':r['feature_sha256']}
def cos(a,b):
 den=np.linalg.norm(a)*np.linalg.norm(b)
 return float(np.dot(a,b)/den)if den>0 else None
def nearest(ref,test):
 rows=[x for x in ref if x['eventful']];req(bool(rows),'actual training eventful reads')
 M=np.stack([x['read']/np.linalg.norm(x['read'])for x in rows]);labels=np.array([x['target']for x in rows]);result=[]
 for z in test:
  w=dict(key=z['key'],tag=z['tag'],target=z['target'],eventful=z['eventful'],native_winner=z['winner'],native_exact=z['exact'])
  if not z['eventful']:result.append(dict(w,status='eventless'));continue
  x=z['read']/np.linalg.norm(z['read']);d=M@x;top=float(d.max());ls=set(int(k)for k in labels[d>=top-1e-7])
  label=next(iter(ls))if len(ls)==1 else None
  positive=d[labels==z['target']];negative=d[labels!=z['target']]
  result.append(dict(w,status='tie'if label is None else 'correct'if label==z['target']else'wrong',detached_winner=label,cosine=top,margin=float(positive.max()-negative.max())if len(positive)and len(negative)else None))
 cnt=Counter(z['status']for z in result)
 return {'refs':len(rows),'count':len(test),'status':cnt,'native_eventful_first_correct':sum(z['eventful']and z['winner']==z['target']for z in test),'cases':result}
def diag(path,kind):
 r=read(path);s=r[0];req(r[-1]['status']=='COMPLETE','qualified raw native owner')
 tags=('post-A','final-A','final-B')if kind=='continual'else('post-A',)
 panels={(z['tag'],z['key']):observation(z)for z in r if z['stage']=='panel'and z['tag']in tags}
 final=[v for (tag,k),v in panels.items()if tag in (('final-A','final-B')if kind=='continual'else('post-A',))]
 # Training-only actual read reference. A/B final-state known training sources,
 # no heldout usage. Compare eventful probe to true learned choice.
 ref=[z for z in final if z['split']=='train'];test=[z for z in final if z['split']=='heldout'];nn=nearest(ref,test)
 groups=defaultdict(set)
 for x in final:
  if x['eventful']:groups[x['read_sha']].add(x['target'])
 pairs=[];drift=[]
 for x in final:
  if kind=='continual' and x['tag']=='final-A':
   old=panels['post-A',x['key']];y=panels['final-B','B-'+x['key']]
   if old['eventful']and x['eventful']:drift.append({'key':x['key'],'cosine':cos(old['read'],x['read']),'retained':x['exact']})
  elif kind=='event' and '-north-'in x['key']:y=panels['post-A',x['key'].replace('-north-','-south-')]
  elif kind=='path' and '-path0-'in x['key']:y=panels['post-A',x['key'].replace('-path0-','-path1-')]
  else:continue
  pairs.append(dict(key=x['key'],split=x['split'],both_eventful=x['eventful']and y['eventful'],cosine=cos(x['read'],y['read'])if x['eventful']and y['eventful']else None,same_actual_read=x['read_sha']==y['read_sha'],native_same_winner=x['winner']==y['winner'],both_native_exact=x['exact']and y['exact']))
 vals=[x['cosine']for x in pairs if x['cosine']is not None]
 return {'source':s['source'],'seed':s['seed'],'mode':s['mode'],'kind':kind,'actual_reference_eventful_reads':sum(x['eventful']for x in ref),'exact_read_alias_groups_conflicting_targets':sum(len(v)>1 for v in groups.values()),'paired':{'count':len(pairs),'both_eventful':len(vals),'same_actual_read':sum(x['same_actual_read']for x in pairs),'same_winner':sum(x['native_same_winner']for x in pairs),'median_cosine':statistics.median(vals)if vals else None,'min_cosine':min(vals)if vals else None,'max_cosine':max(vals)if vals else None,'cases':pairs},'A_pre_post_drift':{'eventful_pairs':len(drift),'median_cosine_retained':statistics.median(v)if(v:=[x['cosine']for x in drift if x['retained']])else None,'median_cosine_lost':statistics.median(v)if(v:=[x['cosine']for x in drift if not x['retained']])else None,'cases':drift},'detached_train_only_nearest_read':nn}
def main():
 p=argparse.ArgumentParser();p.add_argument('--continual',type=Path,required=True);p.add_argument('--event',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 out={}
 for name in ('same-off','same-context','facet-off','facet-context','key-off','key-context'):out[name]=diag(a.continual/(name+'.jsonl.gz'),'continual')
 for name in ('off','context','swapped'):out['event-'+name]=diag(a.event/(name+'.jsonl.gz'),'event')
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
 for k,v in out.items():print(k,'actual paired cos',v['paired']['median_cosine'],'conflicting exact read groups',v['exact_read_alias_groups_conflicting_targets'],'detached NN',v['detached_train_only_nearest_read']['status'],'native first correct',v['detached_train_only_nearest_read']['native_eventful_first_correct'])
if __name__=='__main__':main()
