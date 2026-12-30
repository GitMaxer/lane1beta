#!/usr/bin/env python3
"""Independent actual transport bottleneck localization, no owner."""
import argparse,base64,json,collections,hashlib
from pathlib import Path
import numpy as np
from onset_source import canon,sha,require

def arr(r):
 b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(r['dtype'])).reshape(r['shape']);require(sha(b)==r['sha256']and np.isfinite(a).all(),'exact native bytes');return a

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();arms=collections.defaultdict(list);terminal=None;doses=collections.defaultdict(list)
 with a.raw.open('rb')as f:
  for line in f:
   h.update(line);r=json.loads(line)
   if r['stage']=='terminal':terminal=r
   if r['stage']=='replay_step':doses[r['arm']].append(r['actual_W_delta'])
   if r['stage']!='panel':continue
   arm=r['arm'];onc=[x for x in r['onset']if x['stage']=='onset_cue'];lo=[x for x in r['onset']if x['stage']=='onset_native_logits'];ctx=[x for x in r['onset']if x['stage']=='onset_native_score_context'];require(len(onc)==len(lo)==len(ctx)==1,'actual onset chain available')
   target=r['expected'][0];l=lo[0];v=arr(l['scores']);i=l['tokens'].index(target);others=np.delete(v,i);gap=float(v[i]-others.max());flat=bool(np.all(v==v[0]));c=arr(ctx[0]['context']);b=arr(onc[0]['cue']);q0=r['ranks'][0];qb=base64.b64decode(q0['score_f32_b64'],validate=True);require(sha(qb)==q0['score_f32_sha256'],'actual full score');q=np.frombuffer(qb,dtype='<f4');require(q.size==50257,'full vocab');margin=float(q[target]-max(np.delete(q,target)));ids=r['actual']['decision_ids'];
   # Source-only confidence observables; target used solely for diagnostic metric.
   vv=v-v.max();pr=np.exp(vv);pr/=pr.sum();h0=-float(np.sum(pr*np.log(np.maximum(pr,1e-30))));confidence=1-h0/np.log(len(v))
   pp=[e for e in r['events']if e['stage']=='decoder_component'and e['pos']==0];present=arr(pp[0]['presented'])if pp else None;read=arr(pp[0]['read'])if pp else None
   arms[arm].append(dict(source=r['key'],split=r['split'],row=onc[0]['row'],target=target,apical_flat=flat,apical_winner=l['tokens'][int(v.argmax())],apical_strict_correct=not flat and gap>0,apical_argmax_correct=l['tokens'][int(v.argmax())]==target,apical_target_gap=gap,apical_score_span=float(v.max()-v.min()),apical_centered_l2=float(np.linalg.norm(v-v.mean())),apical_entropy_confidence=confidence,score_context_norm=float(np.linalg.norm(c)),cue_to_score_context_cos=float(b@c/(np.linalg.norm(b)*np.linalg.norm(c)))if np.linalg.norm(c)>1e-12 else None,native_first_winner=int(q.argmax()),actual_first=ids[0]if ids else None,full_target_gap=margin,actual_exact=r['exact'],immediate_eos=r['actual']['immediate_eos'],learned_eos=r['actual']['learned_eos'],presented_sha=pp[0]['presented']['sha256']if pp else None,read_sha=pp[0]['read']['sha256']if pp else None,score_sha=q0['score_f32_sha256']))
 require(terminal and terminal['status']=='COMPLETE','actual terminal required')
 summary={}
 for arm,z in arms.items():
  require(len(z)==16,'complete actual arm')
  summary[arm]=dict(n=len(z),apical_flat=sum(x['apical_flat']for x in z),apical_strict_correct=sum(x['apical_strict_correct']for x in z),apical_argmax_correct=sum(x['apical_argmax_correct']for x in z),actual_exact=sum(x['actual_exact']for x in z),immediate_eos=sum(x['immediate_eos']for x in z),learned_eos=sum(x['learned_eos']for x in z),medians={k:float(np.median([r[k]for r in z if r[k]is not None]))if any(r[k]is not None for r in z)else None for k in ('apical_target_gap','apical_score_span','apical_centered_l2','apical_entropy_confidence','score_context_norm','cue_to_score_context_cos','full_target_gap')},actual_writer_dose_sum=sum(doses[arm]))
 a.out.write_text(canon(dict(raw_sha256=h.hexdigest(),summary=summary,rows=dict(arms),interpretation='Apical scores are intermediate native evidence not output logits. Flat scores cause source/trace fallback; nonflat creates unit token-code score context replacing source cue in native mesh sum. Actual source onset distinction may improve apical score while full language path worsens. No general efficacy or sleep claim.'))+'\n');print(canon(summary))
if __name__=='__main__':main()
