#!/usr/bin/env python3
"""Actual G14 score coefficient-only diagnostic; no missing token-code reconstruction."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();rows=[];terminal=None
 with a.raw.open('rb') as f:
  for line in f:
   h.update(line);r=json.loads(line)
   if r['stage']=='terminal':terminal=r
   if r['stage']!='panel' or r['arm']!='residual_cal':continue
   q=next(x for x in r['transport']if x['stage']=='g14_context_return');rec=q['actual_scores'];b=base64.b64decode(rec['b64'],validate=True);assert hashlib.sha256(b).hexdigest()==rec['sha256'];v=np.frombuffer(b,dtype=np.dtype(rec['dtype'])).copy().flatten();assert np.isfinite(v).all() and len(v)>1
   # Scores only. Native token IDs and actual code availability are not present in this
   # context receipt; for coefficient variation select top16 score values, ties identical.
   vv=torch.from_numpy(np.sort(v)[::-1].copy()[:16]);w=torch.softmax(vv,dim=0).double();d=w-1./len(w);rows.append(dict(source=r['key'],partition=r['partition'],actual_score_sha=rec['sha256'],top_score_count=len(w),positive_coefficient_l1=float(w.abs().sum()),centered_coefficient_l1=float(d.abs().sum()),centered_coefficient_l2=float(d.norm()),contrast_norm_upper_bound_pre_invalid_filter=float(d.abs().sum()),actual_code_vector_receipts_available=False))
 assert terminal and terminal['status']=='COMPLETE'and len(rows)==24
 keys=['positive_coefficient_l1','centered_coefficient_l1','centered_coefficient_l2'];summary={k:dict(min=float(np.min([r[k]for r in rows])),median=float(np.median([r[k]for r in rows])),max=float(np.max([r[k]for r in rows])))for k in keys};out=dict(raw_sha256=h.hexdigest(),count=len(rows),summary=summary,rows=rows,scope='posttest actual native G14 score coefficients only; no individual get_vec64 receipts, no invalid-filter proof, upper bound valid only conditional all retained code vectors valid, no contrast vector/native behavior or future threshold selection');a.out.write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n');print(json.dumps(summary,sort_keys=True))
if __name__=='__main__':main()
