#!/usr/bin/env python3
"""Independent pure NumPy audit of actual V12b 3601 passive parity. No native owner."""
from pathlib import Path
import argparse,base64,collections,datetime,hashlib,json,math
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
PIN=ROOT/'blue_hmce_engineering/V12B_SOURCE_PINS.json'
def req(c,m):
 if not c:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(v):return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def f32(r,key,n):
 b=base64.b64decode(r[key+'_b64'],validate=True);req(sha(b)==r[key+'_sha'],'actual '+key+' bytes')
 a=np.frombuffer(b,dtype='<f4');req(a.shape==(n,)and np.isfinite(a).all(),'actual '+key+' finite shape')
 return a
def fingerprint_diffs(a,b):
 keys=set(a)-{'stage','mode','raw_owner','timestamps'}
 req(set(a)==set(b),'actual same parity schema')
 return sorted(k for k in keys if a[k]!=b[k])
def timestamp_checks(a,b,ids):
 for t in (a,b):
  req(len(t)==len(ids),'exact timestamp inventory')
  for i,r in enumerate(t):
   req(r['pair_id']==ids[i]and r['path']==['core','language_memory_records',i,'observed_at'],'exact allowed timestamp path and actual pair')
   q=datetime.datetime.fromisoformat(r['value']);req(q.tzinfo is not None and q.utcoffset()==datetime.timedelta(0),'actual UTC timestamp')
 return [dict(path=u['path'],pair_id=u['pair_id'],bare=u['value'],observed=v['value'],equal=u['value']==v['value'])for u,v in zip(a,b)]
def run(path):
 data=path.read_bytes();req(data.endswith(b'\n'),'complete actual raw stream')
 rows=[json.loads(l)for l in data.splitlines()];start=rows[0];req(start['stage']=='start'and start['seed']==3601 and start['tick']==0 and start['teacher_route_authority']is False,'fixed actual phase witness start')
 pins=json.loads(PIN.read_text());req(start['pins']==pins and all(sha((ROOT/k).read_bytes())==v for k,v in pins.items()),'actual frozen donor source pins')
 inv={r['key']:r for r in start['rows']+start['direct']};req(len(inv)==112 and len(start['rows'])==80 and len(start['direct'])==32,'source inventory')
 for r in inv.values():
  req(sha(r['prompt'].encode())==r['raw_sha'],'actual source text SHA');ids=r['response_ids'];req(r['prompt_ids']and 50256 not in r['prompt_ids'] and (not ids if r['response']is None else len(ids)==1 and ids[0]not in r['prompt_ids']),'source excludes actual teacher BPE')
 groups=sorted({tuple(r['group'])for r in start['rows']if r['split']=='train'});probe=[next(r for r in start['rows']if r['split']=='train'and tuple(r['group'])==g) for g in groups];req(len(probe)==4,'four balanced source groups')
 records={};out={}
 for mode in ('bare_stock','stock_observe'):
  ar='parity_'+mode;wr=[r for r in rows if r.get('arm')==ar and r['stage']=='writer'];cr=[r for r in rows if r.get('arm')==ar and r['stage']=='native_pair_credit'];ts=[r for r in rows if r.get('arm')==ar and r['stage']=='training'];fp=[r for r in rows if r['stage']=='passive_parity_arm'and r['mode']==mode]
  req(len(wr)==8 and len(cr)==4 and len(ts)==len(fp)==1,'complete actual 4-lesson parity arms');t=ts[0];f=fp[0]
  req(t['mode']==mode and t['wave']==1 and t['lessons']==[r['key']for r in probe]and t['start_tick']==0 and t['end_tick']==t['physical_ticks']==f['ticks']==40 and t['expected_positions']==t['scored']==8 and t['eventless']==0 and t['native']==f['native']=={'dendritic':8,'hippocampal':4,'sll':8},'actual same source dose/physical update witness')
  q=[];previous=start['W']
  p=[r for r in rows if r.get('arm')==ar and r['stage']=='v12_actual_prepare'];req(len(p)==(4 if mode=='stock_observe'else 0),'actual probe-only source prepare witnesses')
  for i,r in enumerate(probe):
   key=r['key'];lesson=f'wave1-{i}-{key}';targets=r['response_ids']+[50256];credit=cr[i];req(credit['lesson_id']==lesson and credit['mode']==mode and credit['wave']==1 and len(credit['actual'])==2,'actual native credit and lesson')
   if p:
    z=p[i];req(z['source']==key and z['source_sha']==r['raw_sha']and z['token_ids']==r['prompt_ids']and z['address_authority']is False and z['poles'],'actual source prepare no address authority')
   for j,target in enumerate(targets):
    w=wr[2*i+j];x=w['receipt'];c=credit['actual'][j]
    req(w['lesson_id']==x['lesson_id']==lesson and w['wave']==1 and x['position']==j and x['teacher_target']==target and c['target_token_id']==target and c['target_position']==j and c['prefix_ids']==targets[:j] and c['pair_id']==credit['pair_id'] and x['scored'] and x['loss_status']==c['loss_status']=='scored'and c['mesh_event_available'],'actual teacher target/prefix/native scored join')
    d=dict(source=key,position=j,target=target,credit=c,w_applied=x['w_applied'])
    if mode=='stock_observe':
     rr=f32(x,'teacher_read',516);ww=f32(x,'write_read',516);sc=f32(x,'scores',50257)
     req(x['source']==key and x['source_sha']==r['raw_sha']and x['source_split']==r['source_split'] and x['source_group']==r['group'] and x['bpe_sha']==sha(canon(r['prompt_ids'])),'actual writer source-only provenance')
     req(sha(canon({k:v for k,v in x.items()if k!='receipt_sha'}))==x['receipt_sha'],'actual writer receipt SHA')
     req(x['candidate_status']=='passive_exact_stock'and x['cap']is None and x['actual_angle']==0 and x['raw_gain']==x['actual_gain'] and np.array_equal(rr,ww) and x['teacher_read_sha']==x['write_read_sha'],'actual passive read/gain exact')
     req(x['w_before']==previous==x['delta_certificate']['before'] and x['w_after']==x['actual_after']==x['delta_certificate']['expected_after'] and abs(x['w_applied']-x['actual_delta_norm'])<=2e-6 and abs(x['w_applied']-x['delta_certificate']['rounded_norm'])<=2e-6,'actual native W path and certificate receipt')
     previous=x['w_after'];col=x['target_col'];req(col==target and x['score_count']==50257 and int(np.argmax(sc))==c['predicted_before_update'] and float(sc[col])==x['target_score'] and float(sc.max())==x['top_score'] and int((sc>sc[col]).sum())+1==x['target_rank'],'actual full score target and native predicted ID')
     expected=1.-float(np.exp(float(sc[col])-float(sc.max()))/np.exp(sc.astype(float)-float(sc.max())).sum());req(abs(expected-x['teacher_error'])<2e-6,'actual target error numeric (not full error hash recreation)')
     ticks=list(range(i*10+3+j*4,i*10+7+j*4));req(x['ticks']==ticks and x['actual_phase']['position']==j and x['actual_phase']['onset']==(j==0)and len(x['actual_phase']['active'])==4,'actual full-window teacher frame timing')
     d.update(read_sha=x['teacher_read_sha'],read_norm=float(np.linalg.norm(rr)),score_sha=x['scores_sha'],actual_target_rank=x['target_rank'],actual_target_score=x['target_score'],actual_top_score=x['top_score'],actual_target_error=x['teacher_error'],physical_ticks=ticks,active=x['actual_phase']['active'],w_before=x['w_before'],w_after=x['w_after'],receipt_sha=x['receipt_sha'])
    q.append(d)
  if mode=='stock_observe':req(previous==f['W'],'actual final W hash joins chain')
  req(f['pair_credit']==[r['actual']for r in cr],'actual parity summary pair-credit exact')
  records[mode]=(wr,cr,t,f);out[mode]=dict(training=t,writer_rows=q,fingerprint={k:v for k,v in f.items()if k!='pair_credit'})
 a=records['bare_stock'];b=records['stock_observe']
 for r,z in zip(a[0],b[0]):
  fields=('lesson_id','loss_status','position','scored','teacher_target','w_applied');req(all(r['receipt'][k]==z['receipt'][k]for k in fields),'actual bare vs observed writer shared fields exact')
 req([r['actual']for r in a[1]]==[r['actual']for r in b[1]],'actual native teacher score credit parity')
 ids=[r['pair_id']for r in a[1]];timestamps=timestamp_checks(a[3]['timestamps'],b[3]['timestamps'],ids);diff=fingerprint_diffs(a[3],b[3]);gate=[r for r in rows if r['stage']=='passive_exact_parity'];term=rows[-1]
 req(len(gate)==1 and gate[0]['mismatches']==diff and gate[0]['matched']==(not diff) and gate[0]['all_nontimestamp_state_including_rng_exact']==(not diff),'independent strict digest verdict')
 req(gate[0]['raw_owner_signatures']==[a[3]['raw_owner'],b[3]['raw_owner']] and gate[0]['normalized_signatures']==[a[3]['normalized_owner'],b[3]['normalized_owner']]and gate[0]['only_normalized_paths']==[r['path']for r in timestamps],'actual digest/path inventory')
 req(diff==['normalized_owner']and term['stage']=='terminal'and term['status']=='FAIL'and term['release_permitted']is False,'frozen actual negative outcome, no passive admission')
 req(not any(r['stage'] in ('panel','v12_same_owner_pair','v12_join','calibration_gate')for r in rows),'strict gate prevents teacher/free phase witness')
 return dict(scope='Actual V12b passive parity, raw source/score/teacher receipts verified, digest-level only; full state and rollback RNG bytes not exported. No teacher/free comparison because strict PASS gate failed.',raw=dict(bytes=len(data),sha256=sha(data),lines=len(rows)),source_pins_sha=sha(PIN.read_bytes()),seed=3601,counts=dict(collections.Counter(r['stage']for r in rows)),initial_owner=start['owner'],initial_W=start['W'],mismatch=diff,timestamps=timestamps,arms=out,gate=gate[0],terminal=term)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.raw);a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');print(d['raw'],d['mismatch'],d['terminal']['status'])
