"""Actual G6 v3 zero-transfer opposing acquired badge score margins; no owner."""
import argparse,base64,collections,json,statistics,hashlib
from pathlib import Path
import numpy as np
from audit_badge import prefix_read,arr,cos,req,sha
def stats(v):
 v=[float(x)for x in v if x is not None];return dict(n=len(v),median=statistics.median(v) if v else None,min=min(v) if v else None,max=max(v) if v else None)
def run(path,ref):
 pref=ref['prefix'];known=ref['qualified_prior_map'];panels=collections.defaultdict(dict);meta={};term=set()
 for r,info in prefix_read(path,pref['complete_prefix_bytes']):
  if r is None:req(info['complete_prefix_sha256']==pref['complete_prefix_sha256'],'exact audited prefix bytes');break
  if r['stage']=='zero_relation_inventory':meta={z['key']:z for z in r['cases']}
  if r.get('phase')!='zero_relation':continue
  if r['stage']=='arm_terminal':term.add(r['arm'])
  if r['stage']!='panel':continue
  m=meta[r['key']];t=m['teacher_provenance'];q=t['queried_ref']
  if not m['qualified_prior']:req(not m['response_ids'] and m['response'] is None,'unqualified no target');continue
  req(q in known and [m['response'],t['component_receipt']]==known[q] and len(m['response_ids'])==1,'actual acquired badge provenance')
  rank=[x for x in r['ranks']if x['position']==0];req(len(rank)==1,'first full rank');x=rank[0];b=base64.b64decode(x['score_f32_b64'],validate=True);req(sha(b)==x['score_f32_sha256'],'actual full score SHA');scores=np.frombuffer(b,dtype='<f4');req(scores.shape==(50257,) and np.isfinite(scores).all() and x['eventful'] and int(np.argmax(scores))==x['winner'],'actual full vocabulary argmax')
  read=[e['read']for e in r['events']if e['stage']=='decoder_component' and e['pos']==0];req(len(read)==1,'actual first read');v=arr(read[0]);req(v.shape==(516,),'actual physical read width')
  panels[r['arm']][r['key']]=dict(target=m['response_ids'][0],winner=x['winner'],score=scores,read=v,score_sha=x['score_f32_sha256'],read_sha=read[0]['sha256'])
 req(term==set(ref['zero_completed']) and all(len(panels[a])==20 for a in term),'completed exact source target inventory')
 out=dict(scope='Actual zero relation, prior-qualified badge receipts only; margin against opposite known badge; no target fed to organism, no cause claim.',raw_prefix=pref,arms={})
 for arm in ref['zero_completed']:
  out['arms'][arm]={}
  for typ,grp in ref['zero_relation'][arm]['role_query'].items():
   pair=[]
   for r in grp['pairs']:
    if not(r['both_prior'] and r['target_differs']):continue
    k,l=r['keys'];u,v=panels[arm][k],panels[arm][l];a,b=u['target'],v['target'];du=float(u['score'][a])-float(u['score'][b]);dv=float(v['score'][b])-float(v['score'][a])
    pair.append(dict(keys=[k,l],category=r['category'],left_signed_margin=du,right_signed_margin=dv,paired_selectivity=du+dv,opposite_preference_correct=du>0 and dv>0,actual_both_full_winner=u['winner']==a and v['winner']==b,read_cos=cos(u['read'],v['read']),read_l2=float(np.linalg.norm(u['read']-v['read'])),cue_cos=r['geometry']['returned_cos'],score_sha=[u['score_sha'],v['score_sha']],read_sha=[u['read_sha'],v['read_sha']]))
   req(len(pair)==8,'exact eight independently qualified opposite target pairs')
   out['arms'][arm][typ]=dict(n=len(pair),both_preference_correct=sum(r['opposite_preference_correct']for r in pair),both_full_winner=sum(r['actual_both_full_winner']for r in pair),positive_selectivity=sum(r['paired_selectivity']>0 for r in pair),metrics={k:stats(r[k]for r in pair)for k in ('left_signed_margin','right_signed_margin','paired_selectivity','read_cos','read_l2','cue_cos')},pairs=pair)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('verified_summary',type=Path);p.add_argument('--out',type=Path,required=True);z=p.parse_args();d=run(z.raw,json.loads(z.verified_summary.read_text()));z.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
