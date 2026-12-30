#!/usr/bin/env python3
"""Post-test exact shared code comparison on completed G14 receipts, no native owner."""
import argparse,base64,hashlib,importlib.util,json,subprocess,tempfile
from pathlib import Path
import numpy as np,torch
from onset_source import canon,sha,require
W8='1dbfa15165d857758ebcba0caa091a28d31d968e';W9='ee90b014e7483575809a9a0e7e0eca1262861e46';P8='experiments/knowledge_core_unification/confidence_preserving_apical/transport.py';P9='experiments/knowledge_core_unification/apical_angle_stability/stable.py'
def load(repo,commit,path,name,d):
 b=subprocess.check_output(['git','-C',str(repo),'show',f'{commit}:{path}']);f=Path(d)/f'{name}.py';f.write_bytes(b);spec=importlib.util.spec_from_file_location(name,f);m=importlib.util.module_from_spec(spec);import sys;sys.modules[name]=m;spec.loader.exec_module(m);blob=subprocess.check_output(['git','-C',str(repo),'rev-parse',f'{commit}:{path}']).decode().strip();return m,dict(commit=commit,path=path,blob=blob,sha256=sha(b))
def arr(x):
 b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape']);require(sha(b)==x['sha256']and np.isfinite(a).all(),'actual exact native tensor');return a.copy()
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--repo',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();out=[];stable=[]
 with tempfile.TemporaryDirectory()as d:
  w8,p8=load(a.repo,W8,P8,'wave8_transport',d);w9,p9=load(a.repo,W9,P9,'wave9_stable',d);terminal=None
  with a.raw.open('rb')as f:
   for line in f:
    h.update(line);r=json.loads(line)
    if r['stage']=='terminal':terminal=r
    if r['stage']!='panel' or r['arm']not in ('residual_cal','residual_fixed','residual_deranged'):continue
    q=next(x for x in r['transport']if x['stage']=='g14_context_return');src=arr(q['source_cue']);stock=arr(q['stock_context']);score=arr(q['actual_scores']);actual=arr(q['returned_context']);alpha=q['alpha'];require(q['status']=='source_preserving_residual','all actual G14 source residual witnesses');ang=w9.verify_residual(torch.from_numpy(src),torch.from_numpy(actual),alpha);stable.append(dict(source=r['key'],arm=r['arm'],actual_fp64_represented_angle=ang,actual_original_logged_angle=q['angle'],alpha=alpha,diff=abs(ang-alpha)))
    if r['arm']=='residual_cal':
     z=w8.transport(src,stock,score,mode='source_residual',cap=.35);amp=w8.transport(src,stock,score,mode='amplitude_replacement',cap=.35);require(not z.execution_permitted and not amp.execution_permitted,'shared component no native permission');out.append(dict(source=r['key'],partition=r['partition'],actual_g14_rms_alpha=alpha,actual_g14_angle=q['angle'],wave8_entropy_confidence=z.confidence,wave8_nominal_angle=z.nominal_angle,wave8_represented_angle=z.actual_angle,wave8_pure_amplitude=float(np.linalg.norm(amp.vector)),wave8_status=z.status))
  require(terminal and terminal['status']=='COMPLETE'and len(out)==24 and len(stable)==72,'completed actual G14 posttest sources')
 summ={k:dict(min=float(np.min([r[k]for r in out])),median=float(np.median([r[k]for r in out])),max=float(np.max([r[k]for r in out])))for k in ('actual_g14_rms_alpha','wave8_entropy_confidence','wave8_nominal_angle','wave8_represented_angle','wave8_pure_amplitude')};a.out.write_text(canon(dict(raw_sha256=h.hexdigest(),wave8=p8,wave9=p9,summary=summ,wave9_actual_g14_residuals_verified=len(stable),wave9_max_angle_error=max(r['diff']for r in stable),rows=out,numeric_verifier_rows=stable,scope='posttest detached exact shared code comparison on already completed actual G14 scores/cues; no native Wave8 run, no outcome tuning or production permission'))+'\n');print(canon(dict(summary=summ,wave9_actual_g14_residuals_verified=len(stable),wave9_max_angle_error=max(r['diff']for r in stable))))
if __name__=='__main__':main()
