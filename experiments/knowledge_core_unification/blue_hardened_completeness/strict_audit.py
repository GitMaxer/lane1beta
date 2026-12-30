"""Independent exact Blue05I archive completeness audit (no native execution).
Historical partial receipts are valid observations, never a qualified run.
"""
from __future__ import annotations
import argparse,base64,collections,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
from sidecar_audit_contract import verify_sidecar_snapshot,hex_sha
VOCAB=50257
EXPECTED_ARMS=('stock','slack_compensated')
MAX_RAW=600*1024**2

def require(c,m):
 if not c:raise ValueError(m)
def hashfile(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()

def archive(index):
 info=json.loads(index.read_text());require(type(info['raw_bytes']) is int and 0<info['raw_bytes']<=MAX_RAW and 1<=len(info['parts'])<=32,'bounded declared archive')
 total=hashlib.sha256();nbytes=lines=0;bad_tail=0
 for i,p in enumerate(info['parts']):
  path=index.parent/p['file'];require(path.parent==index.parent and path.stat().st_size==p['bytes'] and hashfile(path)==p['sha256'],'exact compressed archive part')
  nb=nl=0
  with gzip.open(path,'rb')as f:
   for b in f:
    nb+=len(b);nl+=1;nbytes+=len(b);lines+=1;require(len(b)<=16*1024**2 and nbytes<=MAX_RAW,'bounded raw receipt line/archive');total.update(b)
    try:r=json.loads(b)
    except (ValueError,UnicodeError):
     require(i==len(info['parts'])-1 and nl==p['lines'] and not b.endswith(b'\n'),'malformed interior raw receipt');bad_tail=len(b);continue
    require(type(r)is dict and type(r.get('stage'))is str,'typed actual receipt');yield r
  require(nb==p['raw_bytes'] and nl==p['lines'],'exact part raw inventory')
 require(nbytes==info['raw_bytes'] and lines==info['lines'] and total.hexdigest()==info['raw_sha256'],'exact entire raw receipt archive')
 yield dict(stage='_archive_integrity',raw_sha256=total.hexdigest(),raw_bytes=nbytes,raw_lines=lines,partial_tail_bytes=bad_tail)

def key_inventory(want,rows):return len(rows)==len(want) and len({r['key'] for r in rows})==len(rows) and {r['key'] for r in rows}==want

def teacher_inventory(cases,rows,failures):
 want={x['key']for x in cases.values()if x['split']=='heldout' and not x['key'].startswith('B-')}
 return len(want)==8 and key_inventory(want,rows) and not failures

def sidecar_snapshot(cases,aq,anchor):
 a=dict(rows=aq['rows'],sidecar_sha=anchor['sidecar_sha'],sidecar_records=anchor['sidecar_records'])
 return aq['owner']==anchor['owner'] and aq['W']==anchor['W'] and verify_sidecar_snapshot(list(cases.values()),a)

def check_panel(z,cases):
 source=cases[z['key']];require(z['split']==source['split'] and z['expected']==(source['response_ids']+[50256] if source['response_ids'] else None),'exact panel source/target')
 raw=z['actual'];want=z['expected'];rr=z['ranks'];rc=z['receipts'];require(len(rr)==len(rc)>0,'actual score receipt inventory')
 for r,receipt in zip(rr,rc):
  b=base64.b64decode(r['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4');require(len(v)==VOCAB and np.isfinite(v).all() and hashlib.sha256(b).hexdigest()==r['score_f32_sha256'],'actual full score SHA and shape')
  if r['eventful']:require(int(v.argmax())==r['winner']==receipt['argmax'],'actual native winner')
 if want:require(z['exact']==(raw['decision_ids']==want and raw['learned_eos'] and raw['eventless_decisions']==0 and raw['observed_output'].strip()==source['response']),'actual exact free learned EOS')
 selected=[r for r in z['scoped']if r['stage']=='scoped_selected_row' and r['authority']]
 if z['tag']=='negative':require(not selected,'false source authority')
 return dict(key=z['key'],tag=z['tag'],split=z['split'],exact=z['exact'],eventful=rr[0]['eventful'],owner=z['owner_after'])

def complete_arm(arm,cases,anchor,aq):
 if arm.get('start') is None:return False,['arm not started']
 errors=[];start=arm['start'];expected_A={x['key']for x in cases.values()if x['split'] in ('train','heldout')and not x['key'].startswith('B-')};expected_B={x['key']for x in cases.values()if x['key'].startswith('B-')};negative={x['key']for x in cases.values()if x['split']=='negative'}
 def chk(v,msg):
  if not v:errors.append(msg)
 chk(start['owner']==anchor['owner']and start['sidecar']==anchor['sidecar']and start['clock']==aq['clock'],'acquired start owner/clock/sidecar mismatch')
 p=arm['panels'];lookup={t:[r for r in p if r['tag']==t]for t in ('final-A','final-B','negative')}
 for k,w in (('final-A',expected_A),('final-B',expected_B),('negative',negative)):chk(key_inventory(w,lookup[k]),'incomplete/duplicate '+k+' inventory')
 owners={r['owner'] for r in p};chk(len(owners)==1,'different panel owner')
 chk(arm['waves']==[4,5,6] and arm['paired']==96 and len(arm['writer'])==len(arm['live'])==192,'incomplete B chronology/writer receipts')
 for w,l in zip(arm['writer'],arm['live']):
  if not all(w[k]==l[k]for k in ('lesson_id','target','position','scored','w_before','w_after')) or abs(w['w_applied']-l['applied_native_norm'])>1e-6:errors.append('W writer/live receipt mismatch');break
 chk(key_inventory(expected_A|expected_B,arm['authority']),'incomplete native eligible-row authority inventory')
 for auth in arm['authority']:
  chk(all(r in auth['eligible']for r in auth['selected']) and all(a['row'] is None or a['row'] in auth['selected'] and a['trace_status']=='unique'for a in auth['apical']),'inverse/foreign selected fact authority')
 chk(teacher_inventory(cases,arm['teacher'],arm['teacher_failure']),'incomplete/duplicate held teacher prefix inventory')
 for t in arm['teacher']:
  src=cases[t['key']];z=t['actual'];tr=z.get('token_rank_trace',[]);stop=z.get('termination',{});chk(t['split']=='heldout' and t['reference']==src['response'] and t['owner_after']in owners and z.get('available') is True and z['token_count']==1 and len(tr)==1 and tr[0].get('candidate_count')==VOCAB and tr[0].get('position')==0 and tr[0].get('gold_token_id')==src['response_ids'][0] and stop.get('available') is True and stop.get('position')==1 and stop.get('target_token')==50256,'teacher prefix source/position/owner mismatch')
 delta=arm['delta'];chk(delta is not None and delta['W_A']==anchor['W']and hex_sha(delta['W_B']) and all(math.isfinite(delta[k])and delta[k]>=0 for k in ('delta_norm','protected_span_score_change_norm')),'missing/invalid actual terminal W delta')
 term=arm['term'];chk(term is not None and term['status']=='COMPLETE' and term['clock']==1920 and term['final_owner']in owners,'missing/invalid arm terminal')
 if term is not None:
  a,b=lookup['final-A'],lookup['final-B'];chk(term['A_exact']==sum(x['exact']is True for x in a)and term['B_exact']==sum(x['exact']is True for x in b),'terminal free counts mismatch')
 restore=arm['restore'];chk(restore is not None and restore['owner']==anchor['owner']and restore['bank']==anchor['bank']and restore['sidecar']==anchor['sidecar']and restore['clock']==aq['clock'],'missing/invalid exact acquired post-arm restore')
 return not errors,errors

def new_arm():return dict(start=None,panels=[],waves=[],paired=0,writer=[],live=[],authority=[],teacher=[],teacher_failure=[],delta=None,term=None,restore=None)
def audit(rows):
 arms={k:new_arm()for k in EXPECTED_ARMS};start=aq=anchor=terminal=integrity=None;cases={}
 for z in rows:
  st=z['stage']
  if st=='start':start=z;cases={r['key']:r for r in z['cases']};require(z['seed']==3151 and tuple(z['credit_arms'])==EXPECTED_ARMS and len(cases)==51,'fixed fresh 3151 cohort')
  elif st=='A_qualified':aq=z
  elif st=='same_owner_anchor':anchor=z
  elif st=='arm_start':require(arms[z['arm']]['start'] is None,'duplicate arm start');arms[z['arm']]['start']=z
  elif st=='arm_restored':require(arms[z['arm']]['restore'] is None,'duplicate restored arm');arms[z['arm']]['restore']=z
  elif st=='terminal':terminal=z
  elif st=='_archive_integrity':integrity=z
  elif z.get('credit_arm') in arms:
   a=arms[z['credit_arm']]
   if st=='panel':a['panels'].append(check_panel(z,cases))
   elif st=='training':require(z['physical_ticks']==320 and z['expected_positions']==64 and len(z['lessons'])==32,'actual per-wave chronology');a['waves'].append(z['wave'])
   elif st=='native_pair_credit':a['paired']+=1
   elif st=='writer':a['writer'].append(z['receipt'])
   elif st=='live_W':
    if z['scored'] and z['credit_arm']=='slack_compensated':require(z['old_reference_margin_after']>=-2e-5,'rounded actual full vocabulary margin reserve')
    a['live'].append(z)
   elif st=='authority_check':a['authority'].append(z)
   elif st=='teacher_prefix':a['teacher'].append(z)
   elif st=='teacher_prefix_failure':a['teacher_failure'].append(z)
   elif st=='actual_terminal_W_delta':a['delta']=z
   elif st=='arm_terminal':a['term']=z
 require(start is not None and aq is not None and anchor is not None and integrity is not None and sidecar_snapshot(cases,aq,anchor),'exact acquired current source sidecar snapshot rehash')
 report={}
 for name,a in arms.items():
  complete,missing=complete_arm(a,cases,anchor,aq);panel={}
  for t in ('final-A','final-B','negative'):
   p=[r for r in a['panels']if r['tag']==t];panel[t]=dict(n=len(p),exact=sum(r['exact']is True for r in p),eventful=sum(r['eventful']for r in p),held=sum(r['exact']is True and r['split']=='heldout'for r in p))
  report[name]=dict(observation_complete=complete,missing=missing,panel=panel,waves=a['waves'],writers=len(a['live']),scored=sum(x['scored']for x in a['live']),teacher_prefix=len(a['teacher']),terminal=a['term'] is not None,restored=a['restore'] is not None)
 complete=all(a['observation_complete']for a in report.values()) and terminal is not None and terminal['status']=='COMPLETE' and terminal['exact_same_owner'] and terminal['final_owner']==anchor['owner'] and not integrity['partial_tail_bytes']
 # Scientific gate remains separate, historical partial never release.
 return dict(status='COMPLETE_OBSERVATION_ONLY' if complete else 'BOUNDED_PARTIAL_OBSERVATIONS',source_sidecar_rehashed=True,archive=integrity,arm_reports=report,terminal=terminal,release_permitted=False)

def main():
 p=argparse.ArgumentParser();p.add_argument('index',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=audit(archive(a.index))
 with a.out.open('x')as f:json.dump(r,f,indent=2,allow_nan=False)
 print(json.dumps({k:v for k,v in r.items()if k!='terminal'},indent=2))
if __name__=='__main__':main()
