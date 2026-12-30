#!/usr/bin/env python3
"""Independent archive validation and post-hoc open-loop composition diagnostic."""
import argparse,collections,gzip,json,hashlib,itertools
from pathlib import Path
import numpy as np
from temporal_bridge_benchmark import event,state,features,observed_transition,law,obj,render
from source_protocol_common import canonical,sha,require

def next_features(first,x,y):
 e=event(first.encode());z=state(e);c=1. if e['context']=='Dawn' else -1.
 rz=np.r_[y[1:8],z[7]*y[0]];refs=(e['sender']['ref'],e['recipient']['ref']);refs=refs if y[0]==1 else refs[::-1];h=hashlib.sha256('|'.join(refs).encode()).digest();nu=np.array([1. if b&1 else -1. for b in h[:8]])
 return np.r_[rz,c*rz,rz*np.roll(rz,1),nu],refs

def next_literal(raw,seed,t):
 a=event(raw.encode());z=state(a);d=0 if a['context']=='Dawn' else 1;y=np.array([z[i]*sgn for i,sgn in law(seed)[d]])
 s,r=a['sender'],a['recipient'];s,r=(s,r)if y[0]==1 else(r,s)
 return render(a['context'],'copper'if y[7]==1 else 'bronze',obj(s['name'],s['ref'],y[1],y[3],y[5]),obj(r['name'],r['ref'],y[2],y[4],y[6]),t)

def check(path,emit):
 src={};byseed={}
 for f in path.glob('sources_*.json'):
  seed=int(f.stem.split('_')[-1]);rows=json.load(f.open());byseed[seed]=rows;src[seed]={r['id']:r for r in rows}
  require(len(rows)==512 and len(src[seed])==512,'source inventory')
  for r in rows:
   require(r['raw']==r['first']+'; '+r['second'] and sha(r['raw'].encode())[:32]==r['id'],'literal source exact');require(np.array_equal(features(r['first'].encode()),r['x'])and np.array_equal(observed_transition(r['first'].encode(),r['second'].encode()),r['y']),'first-only input and observed next target')
  for a,b in itertools.combinations(('fit','cal','held'),2):
   x,y=([r for r in rows if r['split']==k]for k in (a,b));require(not{r['group']for r in x}&{r['group']for r in y} and not{tuple(r['pattern'])for r in x}&{tuple(r['pattern'])for r in y}and not{r['template']for r in x}&{r['template']for r in y},'source disjoint')
 stats=collections.Counter();struct={};writes=collections.Counter();updates=collections.Counter();comp=[];maxdose=0
 for line in gzip.open(path/'receipts.jsonl.gz','rt'):
  r=json.loads(line);k=r['kind'];stats[k]+=1
  if k=='write':
   s=src[r['seed']][r['source']];t=src[r['seed']][r.get('observed_target_source',r.get('target_source'))];require(s['split']==t['split']=='fit'and s['domain']==t['domain']==r['order'][r['phase']],'only FIT chronological observation writes');require((s['id']!=t['id'])==(r['mode']=='deranged'),'exact source-pair derangement only sham');maxdose=max(maxdose,abs(r['dose']-.02));require(abs(r['dose']-.02)<2e-9,'strict represented dose');writes[(r['seed'],tuple(r['order']),r['mode'],r['phase'],r.get('trial',False),r.get('schedule',0))]+=1
  if k=='structure'and 'matched_total'in r:
   require(abs(r['dose']+r['radial_dose']-r['matched_total'])<2e-12,'exact matched structural path');key=(r['seed'],tuple(r['order']),r['phase'],r['epoch']);struct.setdefault(key,[]).append(r['matched_total'])
  if k=='panel':
   m=np.array(r['operator']);pred=r['predictions'];require(r['parameter_count']==r['inference_multiply_count']==80,'matched param/MAC');require(len(pred)==(384 if r.get('trial',False)else 512),'complete panel')
   for q in pred:
    s=src[r['seed']][q['id']];p=m@features(s['first'].encode());y=np.where(p>=0,1,-1);t=observed_transition(s['first'].encode(),s['second'].encode());require(np.allclose(p,q['prediction'],rtol=0,atol=2e-14),'operator panel numerical recomputation');yp=np.where(np.asarray(q['prediction'])>=0,1,-1);require(np.array_equal(yp==t,q['correct']),'actual archived score derived exact membership');mismatch=y!=yp;require(np.all(np.abs(p[mismatch])<2e-14),'only floating arithmetic near-zero tie differences');stats['recomputed_near_zero_sign_ties']+=int(mismatch.sum())
   if r.get('trial',False) or r['phase']!=1:continue
   counts=collections.Counter();detail=[]
   for s in byseed[r['seed']]:
    if s['split']!='held':continue
    x=features(s['first'].encode());first=np.where(m@x>=0,1,-1);nxt,refs=next_features(s['first'],x,first);pred2=np.where(m@nxt>=0,1,-1)
    third=next_literal(s['second'],r['seed'],s['template']);target2=observed_transition(s['second'].encode(),third.encode());true2=event(third.encode());true_ref=true2['sender']['ref'];pred_ref=refs[0]if pred2[0]==1 else refs[1];supplied=np.where(m@features(s['second'].encode())>=0,1,-1)
    # Second relation must identify role pointer *relative to predicted second*;
    # absolute sender ref plus all seven literal facts is causal open-loop check.
    open_ok=bool(pred_ref==true_ref and np.array_equal(pred2[1:],target2[1:]));first_ok=bool(np.array_equal(first,s['y']));teach_ok=bool(np.array_equal(supplied,target2));rev=np.where(m@features(s['second'].encode())>=0,1,-1);rev_target=observed_transition(s['second'].encode(),s['first'].encode());reverse=bool(np.array_equal(rev,rev_target));counts['n']+=1;counts['step1']+=first_ok;counts['second_observed']+=teach_ok;counts['step2_open']+=open_ok;counts['both_open']+=first_ok and open_ok;counts['reverse_correct']+=reverse
    detail.append(dict(id=s['id'],third=third,third_sha=sha(third.encode()),first=first.tolist(),second_pred=pred2.tolist(),second_observed_pred=supplied.tolist(),true_second_relation=target2.tolist(),predicted_absolute_sender=pred_ref,true_absolute_sender=true_ref,first_ok=first_ok,open_ok=open_ok,reverse_correct=reverse))
   cr=dict(kind='posthoc_open_loop',archive=path.name,seed=r['seed'],order=r['order'],mode=r['mode'],**counts,rows=detail);emit(cr);comp.append({k:v for k,v in cr.items()if k!='rows'})
 for vals in struct.values():require(len(vals)==5 and max(vals)-min(vals)==0,'all five methods identical structural path budget')
 return dict(archive=path.name,stats=dict(stats),max_update_dose_abs_error=maxdose,write_count_groups=len(writes),matched_structural_boundaries=len(struct),composition=comp)

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.root);out=Path(a.out);out.mkdir(exist_ok=False,parents=True)
 f=gzip.GzipFile(filename='',mode='wb',fileobj=(out/'open_loop.jsonl.gz').open('wb'),mtime=0)
 def emit(r):f.write((canonical(r)+'\n').encode())
 reports=[check(root/k,emit)for k in ('r11_primary','r11_confirmation')];f.close();(out/'audit.json').write_text(canonical(reports)+'\n')
if __name__=='__main__':main()
