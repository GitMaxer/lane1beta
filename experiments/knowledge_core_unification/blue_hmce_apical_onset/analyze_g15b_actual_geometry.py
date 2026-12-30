#!/usr/bin/env python3
"""Posttest actual score-code mean/contrast and physical transport diagnostic. No tuning."""
import argparse,base64,collections,hashlib,json
from pathlib import Path
import numpy as np

def arr(x):
 b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape']);assert hashlib.sha256(b).hexdigest()==x['sha256']and np.isfinite(a).all();return a.astype(np.float64)
def cos(a,b):
 a=a.ravel();b=b.ravel();n=float(np.linalg.norm(a)*np.linalg.norm(b));return float(np.clip(np.dot(a,b)/n,-1,1))if n>1e-12 else None
def tangent(src,v):
 q=src/np.linalg.norm(src);return v-float(q@v)*q
def score(x):
 b=base64.b64decode(x['score_f32_b64'],validate=True);a=np.frombuffer(b,dtype='<f4');assert hashlib.sha256(b).hexdigest()==x['score_f32_sha256']and len(a)==50257 and np.isfinite(a).all();return a.astype(np.float64)
def norm(a):return float(np.linalg.norm(a))
def stats(rows,keys):
 out={}
 for k in keys:
  v=[r[k]for r in rows if r.get(k) is not None];out[k]=dict(min=float(np.min(v)),median=float(np.median(v)),max=float(np.max(v)))if v else None
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();panels=collections.defaultdict(dict);inv=[];start=acq=term=None
 with a.raw.open('rb') as f:
  for l in f:
   h.update(l);r=json.loads(l)
   if r['stage']=='start':start=r
   if r['stage']=='acquired_rows':acq=r
   if r['stage']=='score_inventory':inv.append(r)
   if r['stage']=='terminal':term=r
   if r['stage']=='panel':panels[r['arm']][r['key']]=r
 assert term and term['status']=='COMPLETE'and len(inv)==12;cases={r['key']:r for r in start['cases']};rowmap={r['row']:r for r in acq['rows']};vocab=acq['active_tokens'];code_geometry=[]
 for r in inv:
  c=r['contrast'];scores=arr(r['scores']);target=rowmap[r['row']]['trace'][0];i=vocab.index(target);rec=dict(source=r['source'],partition=r['partition'],group=r['group'],contrast_status=c['status'],native_swr_strict_gap=float(scores[i]-max(np.delete(scores,i))),strict_target_top1=bool(scores[i]>max(np.delete(scores,i))),score_span=float(scores.max()-scores.min()))
  if c['status']=='qualified_centered_contrast':
   src=arr(r['cue']);U=arr(c['codes']);w=arr(c['weights']);mu=U.mean(axis=0);delta=arr(c['delta']);positive=arr(c['positive_unnormalized']);assert np.max(np.abs(mu+delta-positive))<1e-6;rec.update(uniform_mean_norm=norm(mu),centered_delta_norm=norm(delta),positive_mixture_norm=norm(positive),delta_to_mean_norm=norm(delta)/max(1e-30,norm(mu)),source_positive_cos=cos(src,positive),source_centered_cos=cos(src,delta),uniform_positive_cos=cos(mu,positive),uniform_centered_cos=cos(mu,delta),positive_centered_cos=cos(positive,delta),positive_centered_tangent_cos=cos(tangent(src,positive),tangent(src,delta)))
  code_geometry.append(rec)
 baseline=panels['no_replay_typed'];fallback=panels['fallback'];assert set(baseline)==set(fallback)==set(cases);out={};summ={}
 for arm,z in panels.items():
  assert set(z)==set(cases);rr=[]
  for k,r in z.items():
   c=cases[k];b=baseline[k];f=fallback[k];target=r['expected'][0];p0=r['ranks'][0];s0=score(p0);fs=score(f['ranks'][0]);actual=r['actual'];tag='g14'if arm in ('no_replay_typed','stock_normalized')else'g15b';q=[x for x in r['transport']if x['stage']==tag+'_context_return'];ft=[x for x in r['transport']if x['stage']==tag+'_fused_transport'];n=[x for x in r['transport']if x['stage']==tag+'_actual_native_onset'];rec=dict(source=k,partition=c['partition'],group=c['group'],split=c['split'],exact=r['exact'],first_correct=bool(p0['eventful']and p0['winner']==target),immediate_eos=actual['immediate_eos'],learned_eos=actual['learned_eos'],full_target_gap=float(s0[target]-max(np.delete(s0,target))),target_eos_gap=float(s0[target]-s0[50256]),target_eos_gap_delta_vs_fallback=float((s0[target]-s0[50256])-(fs[target]-fs[50256])),full_first_score_relative_l2_vs_fallback=norm(s0-fs)/max(norm(s0),norm(fs),1e-30),first_score_equal_fallback=p0['score_f32_sha256']==f['ranks'][0]['score_f32_sha256'],all_scores_equal_baseline=[x['score_f32_sha256']for x in r['ranks']]==[x['score_f32_sha256']for x in b['ranks']],decisions_equal_baseline=actual['decision_ids']==b['actual']['decision_ids'])
   if q:
    assert len(q)==len(ft)==len(n)==1;qq=q[0];src=arr(qq['source_cue']);stock=arr(qq['stock_context']);y=arr(qq['returned_context']);fused=arr(ft[0]['actual_fused_input']);fused_f=next((x for x in f['transport']if x['stage']=='g15b_fused_transport'),None);dc=next((x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0),None);fdc=next((x for x in f['events']if x['stage']=='decoder_component'and x['pos']==0),None);rec.update(transport_status=qq['status'],actual_angle=qq['angle'],actual_context_norm=norm(y),actual_ca3_norm=n[0]['actual_ca3_norm'],source_return_cos=cos(src,y),positive_return_cos=cos(stock,y),fused_fallback_cos=cos(fused,arr(fused_f['actual_fused_input']))if fused_f else None,first_read_fallback_cos=cos(arr(dc['read']),arr(fdc['read']))if dc and fdc else None)
   rr.append(rec)
  out[arm]=rr;summ[arm]={}
  for part in ('fit','cal','held','all'):
   z0=[r for r in rr if part=='all'or r['partition']==part];summ[arm][part]=dict(n=len(z0),exact=sum(r['exact']for r in z0),first_correct=sum(r['first_correct']for r in z0),immediate_eos=sum(r['immediate_eos']for r in z0),learned_eos=sum(r['learned_eos']for r in z0),first_score_equal_fallback=sum(r['first_score_equal_fallback']for r in z0),all_scores_equal_baseline=sum(r['all_scores_equal_baseline']for r in z0),stats=stats(z0,('actual_angle','actual_context_norm','actual_ca3_norm','source_return_cos','fused_fallback_cos','first_read_fallback_cos','full_target_gap','target_eos_gap','target_eos_gap_delta_vs_fallback','full_first_score_relative_l2_vs_fallback')))
 summary=dict(raw_sha256=h.hexdigest(),actual_code_geometry=code_geometry,actual_code_geometry_stats=stats(code_geometry,('native_swr_strict_gap','score_span','uniform_mean_norm','centered_delta_norm','positive_mixture_norm','delta_to_mean_norm','source_positive_cos','source_centered_cos','uniform_positive_cos','uniform_centered_cos','positive_centered_cos','positive_centered_tangent_cos')),native_intermediate_strict_top1=sum(r['strict_target_top1']for r in code_geometry),arms=summ,rows=out,claim_boundary='posttest actual native token code mean/centered contrast, physical source-preserving transport diagnostic; no held tuning, no external answer selection, not new knowledge acquisition');a.out.write_text(json.dumps(summary,sort_keys=True,separators=(',',':'))+'\n');print(json.dumps(dict(actual_code_geometry_stats=summary['actual_code_geometry_stats'],native_intermediate_strict_top1=summary['native_intermediate_strict_top1'],arms={k:v['all']for k,v in summ.items()}),sort_keys=True))
if __name__=='__main__':main()
