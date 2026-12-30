#!/usr/bin/env python3
"""Actual ordinary writer with source-key cue: retention read/phase localization.
No native owner, no off-policy output reconstruction, no W-vs-physiology causal inference.
"""
import argparse,base64,gzip,hashlib,json,math,struct
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
def sha(x):return hashlib.sha256(x).hexdigest()
def req(v,m):
 if not v:raise RuntimeError(m)
def arr(r,n):
 b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype='<f4');req(r['shape']==[n]and r['dtype']=='float32'and len(a)==n and np.isfinite(a).all()and sha(b)==r.get('sha256',r.get('raw_sha')),'exact actual raw tensor');return a.copy(),b
def nsha(b,n):
 raw=str(('torch.float32',(n,))).encode('ascii')+b'\0'+hashlib.sha256(b).digest();return sha(b'ziwago.trainer-handoff.data.v1\0'+b't'+struct.pack('>Q',len(raw))+raw)
def cos(a,b):
 x=a.astype(np.float64);y=b.astype(np.float64);n=np.linalg.norm(x)*np.linalg.norm(y);return float(x@y/n)if n>1e-12 else None
def dist(v):return dict(n=len(v),median=float(np.median(v))if v else None,min=float(min(v))if v else None,max=float(max(v))if v else None)
def run(path):
 h=hashlib.sha256();groups=defaultdict(dict);teacher=defaultdict(lambda:defaultdict(lambda:dict(n=0,scored=0,W=0.)));term=None;count=0
 with gzip.open(path,'rb')as f:
  for l in f:
   h.update(l);count+=1;x=json.loads(l)
   if x['stage']=='writer':
    r=x['receipt'];p=r['position'];req(type(p)is int and p in (0,1) and (r['teacher_target']==50256)==(p==1),'actual native teacher content vs EOS phase');z=teacher[x['wave']][p];z['n']+=1;z['scored']+=int(r['scored']);z['W']+=float(r['w_applied'])
   if x['stage']=='terminal':term=x
   if x['stage']!='v17_actual_free'or x['tag']not in ('A192','A-after-B96','B-before','B96'):continue
   tag=x['tag'];key=x['source_instance_sha'];p=x['actual'];first=x['ranks'][0];target=x['expected'][0];req(first['eventful']and first['target']is None and first['prefix']==[],'actual eventful target-free first read; external expected used only for analysis');b=base64.b64decode(first['score_f32_b64']);s=np.frombuffer(b,dtype='<f4');req(len(s)==50257 and sha(b)==first['score_f32_sha256']and int(s.argmax())==first['winner'],'actual full first score');o=s.copy();o[target]=-np.inf;target_margin=float(s[target]-o.max());e=s.copy();e[50256]=-np.inf;eos_margin=float(s[50256]-e.max());match=[]
   for z in x['events']:
    if z['stage']=='decoder_component'and z['pos']==0:
     read,bb=arr(z['read'],516)
     if nsha(bb,516)==first['feature_sha256']:match.append((z,read))
   req(match,'actual first committed read native hash join');dc,read=match[-1];q=next(z for z in x['source_receipts']if z['stage']=='v17_source_selected');base,_=arr(q['base'],64);trans,_=arr(q['delivered'],64);prep,_=arr(q['postcleanup'],64);sel=next(z for z in x['events']if z['stage']=='selected_query');req(sel['q']['sha256']==q['actual_postcleanup_sha']==dc['q']['sha256'],'exact source-selected q and read join')
   frames=[z for z in x['events']if z['stage']=='physical'];pos0=[z for z in frames if z['position']==0 and not z['prep']]
   req(pos0,'actual first nonprep physical frames');row=dict(source=x['source_id'],category=x['category'],expected=x['expected'],exact=x['exact'],decisions=p['decision_ids'],natural_eos=p['learned_eos'],immediate_eos=p['immediate_eos'],first_correct=first['winner']==target,score_sha=first['score_f32_sha256'],target_margin=target_margin,eos_margin=eos_margin,target_rank=int((s>s[target]).sum())+1,eos_rank=int((s>s[50256]).sum())+1,target_minus_eos=float(s[target]-s[50256]),row=q['selected_row'],base_sha=q['base']['raw_sha'],delivered_sha=q['delivered']['raw_sha'],postcleanup_sha=q['postcleanup']['raw_sha'],read_sha=dc['read']['sha256'],first_route=list(pos0[0]['active']),first_route_set=sorted(pos0[0]['active']),first_ticks=len(pos0),route_traj=[z['active']for z in frames],W=x['owner']['W'],arrays=dict(base=base,delivered=trans,preparation=prep,read=read,score=s.copy()))
   req(key not in groups[tag],'unique actual source instance');groups[tag][key]=row
 req(h.hexdigest()=='685f9089409339fc0450bad766438380dd8ae7940dd399c349852065c314fde0'and term['status']=='ACTUAL_ORDINARY_A192_B96_COMPLETE' and term['exact_original_restore'],'exact complete V17f raw')
 results={}
 for p,q in (('A192','A-after-B96'),('B-before','B96')):
  a,b=groups[p],groups[q];req(set(a)==set(b),'same exact pre/post source cohort');pairs=[]
  for key,x in a.items():
   y=b[key];s={k:bool(x[k]==y[k])for k in ('row','base_sha','delivered_sha','postcleanup_sha','read_sha','score_sha','first_route','first_route_set','first_ticks','route_traj')};c={k:cos(x['arrays'][k],y['arrays'][k])for k in x['arrays']};blocks={}
   for block,sl in [('afferent',slice(0,64)),('history',slice(64,128)),('binding',slice(128,384)),('population',slice(384,512)),('rates',slice(512,516))]:
    u,v=x['arrays']['read'][sl],y['arrays']['read'][sl];blocks[block]=dict(cosine=cos(u,v),L2=float(np.linalg.norm(u-v)))
   pairs.append(dict(source=key,category=x['category'],pre={k:v for k,v in x.items()if k!='arrays'},post={k:v for k,v in y.items()if k!='arrays'},same=s,cosine=c,read_blocks=blocks,target_margin_delta=y['target_margin']-x['target_margin'],target_minus_eos_delta=y['target_minus_eos']-x['target_minus_eos']))
  def summarize(pairs):
   return dict(n=len(pairs),same={k:sum(z['same'][k]for z in pairs)for k in pairs[0]['same']}if pairs else{},cosine={k:dist([z['cosine'][k]for z in pairs if z['cosine'][k]is not None])for k in pairs[0]['cosine']}if pairs else{},blocks={k:dict(cosine=dist([z['read_blocks'][k]['cosine']for z in pairs if z['read_blocks'][k]['cosine']is not None]),L2=dist([z['read_blocks'][k]['L2']for z in pairs]))for k in pairs[0]['read_blocks']}if pairs else{},target_margin_delta=dist([z['target_margin_delta']for z in pairs]),target_minus_eos_delta=dist([z['target_minus_eos_delta']for z in pairs]),immediate_eos=sum(z['post']['immediate_eos']for z in pairs),first_correct=sum(z['post']['first_correct']for z in pairs),exact=sum(z['post']['exact']for z in pairs))
  results[p+'--'+q]=dict(all=summarize(pairs),lost_prior=summarize([z for z in pairs if z['pre']['exact']and not z['post']['exact']]),retained=summarize([z for z in pairs if z['pre']['exact']and z['post']['exact']]),pairs=pairs)
 te={str(w):{str(pos):v for pos,v in d.items()}for w,d in teacher.items()};req(all(sum(v['n']for v in d.values())==64 for d in teacher.values())and len(teacher)==9,'actual native teacher positions all waves');agg={}
 for name,ws in [('A',[1,2,3,4,5,6]),('B',[7,8,9])]:
  agg[name]={str(p):{k:sum(teacher[w][p][k]for w in ws)for k in ('n','scored','W')}for p in (0,1)}
 return dict(raw_sha=h.hexdigest(),lines=count,results=results,teacher_phase_by_wave=te,teacher_phase_aggregate=agg,scope='actual source-key ordinary writer; posthoc physical/read/score drift localization, no separate causal W/read or target intervention',release_permitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=run(a.raw);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(results={k:{i:v for i,v in z.items()if i!='pairs'}for k,z in d['results'].items()},teacher=d['teacher_phase_aggregate']),sort_keys=True))
