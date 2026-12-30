#!/usr/bin/env python3
"""Actual G13c paired physical-order effect size, not language correctness or learning."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np

def tensor(x):
 b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape']);assert hashlib.sha256(b).hexdigest()==x['sha256']and np.isfinite(a).all();return a.astype(np.float64).ravel()
def score(x):
 b=base64.b64decode(x['score_f32_b64'],validate=True);a=np.frombuffer(b,dtype='<f4');assert hashlib.sha256(b).hexdigest()==x['score_f32_sha256']and len(a)==50257 and np.isfinite(a).all();return a.astype(np.float64)
def delta(a,b):
 n=float(np.linalg.norm(a-b));na=float(np.linalg.norm(a));nb=float(np.linalg.norm(b));cos=float(np.dot(a,b)/(na*nb))if na>0 and nb>0 else None;return dict(l2=n,cosine=cos,relative_l2=n/max(na,nb,1e-30),max_abs=float(np.max(np.abs(a-b))))
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();panels={};term=None
 with a.raw.open('rb') as f:
  for line in f:
   h.update(line);r=json.loads(line)
   if r['stage']=='terminal':term=r
   if r['stage']=='panel'and r['arm'].startswith('base_'):panels[(r['arm'],r['key'])]=r
 assert term and term['status']=='COMPLETE_SOURCE_QUALIFIED_DEDUP_DIAGNOSTIC';groups={}
 for (arm,k),r in panels.items():
  if arm=='base_source_qualified':groups.setdefault(r['group'],[]).append(k)
 rows=[]
 for g,(ka,kb)in sorted(groups.items()):
  za,zb=panels[('base_source_qualified',ka)],panels[('base_source_qualified',kb)];sa,sb=panels[('base_stock',ka)],panels[('base_stock',kb)];ra,rb=panels[('base_order_sham',ka)],panels[('base_order_sham',kb)];assert za['split']==zb['split'];physical=lambda r:[x for x in r['events']if x['stage']=='physical'and x['prep']];first=lambda r:next(x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0);qa,qb=physical(za),physical(zb);assert len(qa)==len(qb)==3 and [x['input']['sha256']for x in physical(ra)]==[x['input']['sha256']for x in qb]and [x['input']['sha256']for x in physical(rb)]==[x['input']['sha256']for x in qa];assert first(ra)['read']['sha256']==first(zb)['read']['sha256']and first(rb)['read']['sha256']==first(za)['read']['sha256'];assert ra['ranks'][0]['score_f32_sha256']==zb['ranks'][0]['score_f32_sha256']and rb['ranks'][0]['score_f32_sha256']==za['ranks'][0]['score_f32_sha256'];assert sa['ranks'][0]['score_f32_sha256']==sb['ranks'][0]['score_f32_sha256'];read_a,read_b=tensor(first(za)['read']),tensor(first(zb)['read']);score_a,score_b=score(za['ranks'][0]),score(zb['ranks'][0]);prep=[]
  for i,(x,y)in enumerate(zip(qa,qb)):
   prep.append(dict(step=i,input=delta(tensor(x['input']),tensor(y['input'])),mesh=delta(tensor(x['mesh']),tensor(y['mesh'])),router=delta(tensor(x['router']),tensor(y['router'])),spikes=delta(tensor(x['spikes']),tensor(y['spikes'])),spike_nonzero=[int(np.count_nonzero(tensor(q['spikes'])))for q in (x,y)],active_same=x['active']==y['active']))
  rows.append(dict(group=g,split=za['split'],left=ka,right=kb,prep=prep,first_read=delta(read_a,read_b),full_first_score=delta(score_a,score_b),first_winner_same=za['ranks'][0]['winner']==zb['ranks'][0]['winner'],free_decisions_same=za['actual']['decision_ids']==zb['actual']['decision_ids'],actual_score_margin_from_winner=[float(np.sort(s)[-1]-np.sort(s)[-2])for s in (score_a,score_b)],stock_first_score_exact=True,reverse_physical_read_score_exact=True))
 assert len(rows)==6;summary={}
 for k in ('first_read','full_first_score'):
  summary[k]={m:dict(min=float(np.min([r[k][m]for r in rows])),median=float(np.median([r[k][m]for r in rows])),max=float(np.max([r[k][m]for r in rows])))for m in ('l2','relative_l2','max_abs')};
 summary['first_winner_changed_pairs']=sum(not x['first_winner_same']for x in rows);summary['free_decisions_changed_pairs']=sum(not x['free_decisions_same']for x in rows);out=dict(raw_sha256=h.hexdigest(),pairs=6,summary=summary,rows=rows,scope='posttest actual order effect magnitudes; same vector multiset, same decoder sum (separate audit), fixed known observed literal event source, physical reversal exact. No answer correctness, new acquired knowledge, or selection tuning.');a.out.write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n');print(json.dumps(summary,sort_keys=True))
if __name__=='__main__':main()
