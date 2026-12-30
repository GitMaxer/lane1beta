#!/usr/bin/env python3
"""Independent actual V22 stage-local geometry: source novelty vs acquired row/read aliases.
Post-hoc localization only, no W counterfactual or downstream causal intervention.
"""
import argparse,base64,hashlib,json,math,struct
from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
PREFIX=b'ziwago.trainer-handoff.data.v1\0'
def sha(b):return hashlib.sha256(b).hexdigest()
def req(v,m):
 if not v:raise RuntimeError(m)
def tensor(r,n):
 b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype='<f4');req(r['shape']==[n]and r['dtype']=='float32'and a.shape==(n,)and np.isfinite(a).all()and sha(b)==r['sha256'],'exact observed tensor');return a.copy(),b

def native_hash(b,n):
 raw=str(('torch.float32',(n,))).encode('ascii')+b'\0'+hashlib.sha256(b).digest();return sha(PREFIX+b't'+struct.pack('>Q',len(raw))+raw)
def cos(a,b):
 aa=a.astype(np.float64);bb=b.astype(np.float64);return float(aa@bb/(np.linalg.norm(aa)*np.linalg.norm(bb)))if np.linalg.norm(aa)*np.linalg.norm(bb)>1e-12 else None

def dist(a):
 return dict(n=len(a),median=float(np.median(a))if a else None,min=float(min(a))if a else None,max=float(max(a))if a else None)
def run(path):
 h=hashlib.sha256();cases=None;groups={};source_rows=[];restores=[];terminal=None
 with path.open('rb')as f:
  for l in f:
   h.update(l);x=json.loads(l)
   if x['stage']=='start':cases={m:{v['key']:v for v in rows}for m,rows in x['cases_by_mapping'].items()};continue
   if x['stage']=='arm_restored':restores.append(x['arm'])
   if x['stage']=='terminal':terminal=x
   if x['stage']!='panel'or x.get('split')=='negative'or x['tag'] not in ('pre','post'):continue
   spec=cases[x['mapping']][x['key']];target=spec['response_ids'][0];req(x['expected']==[target,50256],'hidden target only evaluator join');first=x['ranks'][0];b=base64.b64decode(first['score_f32_b64'],validate=True);score=np.frombuffer(b,dtype='<f4');req(len(score)==50257 and sha(b)==first['score_f32_sha256']and int(score.argmax())==first['winner']and first['eventful'],'actual full first score bytes/argmax');req(first['target']==target,'exact content target');best=float(np.max(np.concatenate((score[:target],score[target+1:]))));margin=float(score[target])-best;req(abs(margin-first['margin'])<1e-5,'actual target full-vocabulary margin')
   hit=[]
   for e in x['events']:
    if e['stage']=='decoder_component'and e['pos']==0:
     v,r=tensor(e['read'],516)
     if native_hash(r,516)==first['feature_sha256']:hit.append((e,v))
   req(len(hit)==1,'unique actual native committed read full score join');e,read=hit[0];g=x['geometry'];t=next(v for v in g if v['stage']=='source_transport');p=next(v for v in g if v['stage']=='prepared_native_cue');q,_=tensor(t['input'],64);trans,_=tensor(t['delivered'],64);prep,_=tensor(p['actual'],64);s=next(y for y in x['events']if y['stage']=='selected_query');req(s['q']['sha256']==p['actual']['sha256']==e['q']['sha256'],'actual selected prepared q/decoder q join');rows=[v['row']for v in g if v['stage']=='actual_apical_context'];phys=[v for v in x['events']if v['stage']=='physical'];dest=dict(key=x['key'],ref=spec['reference'],role=spec['role'],stratum=spec['stratum'],target=target,exact=x['exact'],winner=first['winner'],rank=first['rank'],margin=margin,row=p['selected_row'],q_hash=t['input']['sha256'],transport_hash=t['delivered']['sha256'],prep_hash=p['actual']['sha256'],read_hash=e['read']['sha256'],score_hash=first['score_f32_sha256'],first_tick_count=len([v for v in phys if v['position']==0 and not v['prep']]),first_eventful=first['eventful'],eos=x['actual']['learned_eos'],apical_rows=rows,arrays=dict(q=q,transport=trans,prep=prep,read=read,score=score.copy()));groups.setdefault((x['arm'],x['tag']),[]).append(dest)
 req(h.hexdigest()=='335a2b6fc46f67eca1f606611a9ab45c8d28f8329c8f7dba1569c68ca88e196e'and terminal['status']=='COMPLETE'and len(restores)==4 and len(groups)==8 and all(len(v)==32 for v in groups.values()),'exact complete frozen V22 raw')
 results={};pairdata={}
 for (arm,tag),g in groups.items():
  train=[z for z in g if z['stratum']=='train'];held=[z for z in g if z['stratum']!='train'];alias={}
  for k in ('q_hash','transport_hash','prep_hash','read_hash','score_hash','row'):
   alias[k]=dict(unique_all=len(set(x[k]for x in g)),held_same_key_train=sum(x[k]in{y[k]for y in train if (y['ref'],y['role'])==(x['ref'],x['role'])}for x in held),held_any_train=sum(x[k]in{y[k]for y in train}for x in held))
  bins={};sim=[]
  for i,j in combinations(range(len(train)),2):
   a,b=train[i],train[j];key='same_ref_opposite_role'if a['ref']==b['ref']else 'different_ref_same_role'if a['role']==b['role']else 'different_ref_opposite_role';target='same_target'if a['target']==b['target']else 'different_target';sims={k:cos(a['arrays'][k],b['arrays'][k])for k in a['arrays']};sim.append(dict(a=a['key'],b=b['key'],relation=key,target_relation=target,cosine=sims))
   for k,v in sims.items():
    if v is not None:
     for cat in (key,target):bins.setdefault(cat,{}).setdefault(k,[]).append(v)
  b={c:{k:dist(v)for k,v in d.items()}for c,d in bins.items()};results[arm+'-'+tag]=dict(alias=alias,representative_key_geometry=b,margin=dist([x['margin']for x in g]),wrong_margin=dist([x['margin']for x in g if not x['exact']]),exact_margin=dist([x['margin']for x in g if x['exact']]),first_tick_count=Counter(x['first_tick_count']for x in g),source_rows=[{k:v for k,v in x.items()if k!='arrays'}for x in g],pairwise=sim)
 for m in ('M0','M1'):
  for tag in ('pre','post'):
   a={x['key']:x for x in groups[m+'-source_cue',tag]};b={x['key']:x for x in groups[m+'-common_cue_sham',tag]};req(set(a)==set(b),'same exact source panel')
   same={k:sum(a[z][k]==b[z][k]for z in a)for k in ('q_hash','transport_hash','prep_hash','read_hash','score_hash','winner')};p=[]
   for k,x in a.items():
    y=b[k];s={z:cos(x['arrays'][z],y['arrays'][z])for z in x['arrays']};p.append(dict(key=k,source_correct=x['exact'],sham_correct=y['exact'],source_margin=x['margin'],sham_margin=y['margin'],margin_delta=x['margin']-y['margin'],source_rank=x['rank'],sham_rank=y['rank'],cosine=s))
   fail=[x for x in p if x['source_correct']and not x['sham_correct']];pairdata[m+'-'+tag]=dict(same_exact=same,cosine={k:dist([z['cosine'][k]for z in p if z['cosine'][k]is not None])for k in a[next(iter(a))]['arrays']},source_rescue_count=len(fail),rescued_margin_source=dist([x['source_margin']for x in fail]),rescued_margin_sham=dist([x['sham_margin']for x in fail]),rescued_margin_delta=dist([x['margin_delta']for x in fail]),pairs=p)
 return dict(raw_sha=h.hexdigest(),scope='actual native receipt post-hoc geometry and margin localization only; no W/read intervention, no physical-novel held claim',results=results,comparisons=pairdata,release_permitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=run(a.raw);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps({k:{'same':v['same_exact'],'rescues':v['source_rescue_count'],'delta':v['rescued_margin_delta'],'cos':{k:x['median']for k,x in v['cosine'].items()}}for k,v in d['comparisons'].items()},sort_keys=True))
