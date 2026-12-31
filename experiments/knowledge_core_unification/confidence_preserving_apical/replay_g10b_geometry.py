"""Actual archived G10b source/score-context arithmetic ONLY, no new native event.
Read the donor's original raw stream (gzip pieces may be piped via stdin),
verify entire SHA and exact FP bytes. Original decisions are diagnostics; they
are never inputs to the proposed context rotation.
"""
import argparse,base64,collections,hashlib,json,sys
from pathlib import Path
import numpy as np
from transport import transport
RAW='ef53812de3f06bfb922f574f29dd9e86ea76ccd8efd67d9bab36c9453c5ad078'
def arr(r):
 b=base64.b64decode(r['b64'],validate=True);assert hashlib.sha256(b).hexdigest()==r['sha256'];x=np.frombuffer(b,dtype=np.dtype(r['dtype'])).reshape(r['shape']);assert np.isfinite(x).all();return x

def audit(f):
 h=hashlib.sha256();rows=[];terminal=None;counts=collections.Counter();
 for line in f:
  h.update(line);x=json.loads(line)
  if x['stage']=='terminal':terminal=x
  if x['stage']!='panel':continue
  arm=x['arm'];onc=[r for r in x['onset']if r['stage']=='onset_cue'];lo=[r for r in x['onset']if r['stage']=='onset_native_logits'];ctx=[r for r in x['onset']if r['stage']=='onset_native_score_context'];assert len(onc)==len(lo)==len(ctx)==1
  cue=arr(onc[0]['cue']);v=arr(lo[0]['scores']);replay=arr(ctx[0]['context']);modes=('stock_replacement','amplitude_replacement','source_residual','sham','opposite');out={}
  for m in modes:
   res=transport(cue,replay,v,mode=m);out[m]=dict(status=res.status,confidence=res.confidence,angle=res.actual_angle,nominal=res.nominal_angle,norm=float(np.linalg.norm(res.vector.astype(float))),source_exact=res.vector.tobytes()==cue.tobytes(),vector_sha=hashlib.sha256(res.vector.tobytes()).hexdigest())
  s=out['source_residual'];q=out['sham'];op=out['opposite'];iflat=bool(np.all(v==v[0]));
  if iflat:assert all(y['source_exact']for y in out.values())
  else:assert abs(s['angle']-q['angle'])<2e-7 and abs(s['angle']-op['angle'])<2e-7 and abs(s['norm']-float(np.linalg.norm(cue.astype(float))))<2e-6
  rows.append(dict(arm=arm,key=x['key'],source_cue_sha=onc[0]['cue']['sha256'],context_sha=ctx[0]['context']['sha256'],scores_sha=lo[0]['scores']['sha256'],flat=iflat,original_exact=x['exact'],original_immediate_eos=x['actual']['immediate_eos'],candidate_geometry=out));counts[arm]+=1
 assert h.hexdigest()==RAW and terminal and terminal['status']=='COMPLETE'and all(v==16 for v in counts.values())and len(rows)==80
 groups={}
 for k in sorted(counts):
  z=[r for r in rows if r['arm']==k];groups[k]=dict(n=len(z),flat=sum(x['flat']for x in z),original_exact=sum(x['original_exact']for x in z),original_immediate_eos=sum(x['original_immediate_eos']for x in z),median_confidence=float(np.median([r['candidate_geometry']['source_residual']['confidence']for r in z])),median_angle={m:float(np.median([r['candidate_geometry'][m]['angle']for r in z]))for m in modes},source_fallback=sum(r['candidate_geometry']['source_residual']['source_exact']for r in z))
 return dict(scope='actual archived G10B vectors, new detached geometric counterfactual only; no native prediction, event, or improvement claim',raw_sha256=h.hexdigest(),groups=groups,rows=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',help="path to original raw JSONL or '-' stdin");p.add_argument('--out',required=True,type=Path);a=p.parse_args();f=sys.stdin.buffer if a.raw=='-'else open(a.raw,'rb');r=audit(f);a.out.write_text(json.dumps(r,indent=2)+'\n');print(r['groups'])
