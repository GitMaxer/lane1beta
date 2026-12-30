"""Reconstruct strict train-only reference from published, losslessly verified archive."""
import json,gzip,hashlib,sys
from pathlib import Path
def main(src,dest):
 idx=json.loads((src/'3281.index.json').read_text());h=hashlib.sha256();lines=0;ref=[];anchors={};cases={}
 for item in idx['parts']:
  p=src/item['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']
  with gzip.open(p,'rb')as f:
   for l in f:
    h.update(l);lines+=1;r=json.loads(l)
    if r['stage']=='start':cases={v['key']:v for v in r['cases']}
    if r['stage']=='initial_anchor':anchors['initial']=r['sha256']
    if r['stage']=='same_owner_anchor':anchors.update({k:r[k]for k in ('W','bank','sidecar','epoch','sidecar_sha')})
    if r.get('credit_arm')=='slack_compensated' and r['stage']=='live_W':
     k=r['lesson_id'].split('-',2)[2];c=cases[k];assert c['split']=='train' and len(c['response_ids'])==1 and k.startswith('B-')
     ref.append(dict({k:r[k]for k in ('lesson_id','position','role','target','applied_native_norm','scored')},content=c['response_ids'][0]))
 assert h.hexdigest()==idx['raw_sha256'] and lines==idx['lines'] and len(ref)==192
 dest.write_text(json.dumps(dict(source_raw_sha=h.hexdigest(),anchors=anchors,reference=ref),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
