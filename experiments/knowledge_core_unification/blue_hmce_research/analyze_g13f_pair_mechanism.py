#!/usr/bin/env python3
"""Posthoc paired physical/decision decomposition, after frozen full raw audit.
No target semantics, no extra native inference; actual raw only.
"""
import argparse,base64,collections,hashlib,json,math
from pathlib import Path
import numpy as np
MODES=('stock','marker','common','orthogonal')
def require(c,m):
 if not c:raise RuntimeError(m)
def digest(x):return x.get('sha256')if type(x)is dict else x

def physical(x):return {k:digest(x[k])for k in ('input','active','weights','spikes','mesh','winner','final','router')if k in x}
def stat(xs):return dict(n=len(xs),median=float(np.median(xs)),min=float(min(xs)),max=float(max(xs)))if xs else dict(n=0)
def run(raw,audit):
 a=json.loads(audit.read_text());require(a['terminal_status']=='COMPLETE_READ_ONLY_MARKER_DIAGNOSTIC'and set(a['completed_arms'])==set(MODES),'full frozen independent audit prerequisite');h=hashlib.sha256();start=None;owner=None;terminal=None;rows=collections.defaultdict(dict)
 with raw.open('rb')as f:
  for l in f:
   h.update(l);r=json.loads(l)
   if r['stage']=='start':start=r
   if r['stage']=='common_observed_owner':owner=r
   if r['stage']=='terminal':terminal=r
   if r['stage']!='panel':continue
   require(r['qualified_motor_physical_join'] and 1<=len(r['ranks'])<=2,'actual qualified one/two-position panel');ranks=r['ranks'];second=(ranks[1]if len(ranks)>1 else {})
   frames=[physical(x)for x in r['events']if x['stage']=='physical'];prep=[physical(x)for x in r['events']if x['stage']=='physical'and x['prep']];req=[x['prefix']for x in ranks];mot=next(x for x in r['motor']if x['stage']=='G13F_motor_receipt');motor=np.frombuffer(base64.b64decode(mot['forwarded_motor']['b64'],validate=True),dtype='<f4').astype(np.float64);rows[r['mode']][r['key']]=dict(prep=prep,physical=frames,prefix=req,motor=motor,original_motor=mot['original_motor']['sha256'],first=ranks[0].get('winner')if ranks[0]['eventful']else None,second=second.get('winner')if second.get('eventful')else None,read=[x['feature_sha256']if x['eventful']else None for x in ranks],scores=[x['score_f32_sha256']if x['eventful']else None for x in ranks],decisions=r['actual']['decision_ids'],surface=r['actual']['observed_output'],concepts=r['prep_options'][0]['concepts'],ticks=r['actual']['physical_ticks'])
 require(h.hexdigest()==a['raw_complete_prefix_sha'],'exact frozen audit raw SHA');require(start and owner and terminal and all(len(rows[m])==24 for m in MODES),'complete actual native cohorts')
 pairs={};matched={}
 for m in MODES:
  d=[]
  for p in start['pairs']:
   x,y=rows[m][p['left']],rows[m][p['right']];d.append(dict(left=p['left'],right=p['right'],group=p['group'],motor_pair_l2=float(np.linalg.norm(x['motor']-y['motor'])),motor_pair_angle=float(math.acos(max(-1.,min(1.,float((x['motor']@y['motor'])/(np.linalg.norm(x['motor'])*np.linalg.norm(y['motor']))))))),original_motor_equal=x['original_motor']==y['original_motor'],concepts_equal=x['concepts']==y['concepts'],first_preparation_equal=x['prep'][0]==y['prep'][0],second_preparation_equal=x['prep'][1]==y['prep'][1],third_preparation_equal=x['prep'][2]==y['prep'][2],third_spike_mesh_equal=(x['prep'][2]['spikes'],x['prep'][2]['mesh'])==(y['prep'][2]['spikes'],y['prep'][2]['mesh']),first_token_equal=x['first']==y['first'],second_token_equal=x['second']==y['second'],second_prefix_equal=len(x['prefix'])==len(y['prefix'])==2 and x['prefix'][1]==y['prefix'][1],second_read_equal=len(x['read'])==len(y['read'])==2 and x['read'][1] is not None and x['read'][1]==y['read'][1],second_score_equal=len(x['scores'])==len(y['scores'])==2 and x['scores'][1] is not None and x['scores'][1]==y['scores'][1],decisions_equal=x['decisions']==y['decisions'],left_decisions=x['decisions'],right_decisions=y['decisions'],left_surface=x['surface'],right_surface=y['surface']))
  pairs[m]=dict(rows=d,counts={k:sum(r[k]for r in d)for k in d[0]if k.endswith('_equal')},motor_pair_l2=stat([r['motor_pair_l2']for r in d]),motor_pair_angle=stat([r['motor_pair_angle']for r in d]),matched_second_prefix_n=sum(r['second_prefix_equal']for r in d),second_read_changed_given_matched_prefix=sum(r['second_prefix_equal']and not r['second_read_equal']for r in d),second_score_changed_given_matched_prefix=sum(r['second_prefix_equal']and not r['second_score_equal']for r in d))
  if m!='stock':
   rr=[]
   for k,x in rows[m].items():
    y=rows['stock'][k];rr.append(dict(source=k,concepts_equal=x['concepts']==y['concepts'],first_preparation_equal=x['prep'][0]==y['prep'][0],second_preparation_equal=x['prep'][1]==y['prep'][1],third_preparation_equal=x['prep'][2]==y['prep'][2],first_token_equal=x['first']==y['first'],second_prefix_equal=len(x['prefix'])==len(y['prefix'])==2 and x['prefix'][1]==y['prefix'][1],second_token_equal=x['second']==y['second'],decisions_equal=x['decisions']==y['decisions'],physical_ticks_equal=x['ticks']==y['ticks']))
   matched[m]=dict(rows=rr,counts={k:sum(r[k]for r in rr)for k in rr[0]if k.endswith('_equal')})
 return dict(raw_sha=h.hexdigest(),within_source_marker_pairs=pairs,same_source_vs_stock=matched,scope='posthoc exact physical frame and free argmax/decision parity; second-position score comparison conditional identical actual prefix; no target or learned knowledge')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--audit',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=run(a.raw,a.audit);a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');print({k:v['counts']for k,v in d['within_source_marker_pairs'].items()})
