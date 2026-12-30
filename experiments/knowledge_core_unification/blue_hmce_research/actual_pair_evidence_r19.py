"""Extract exact genuine singleton source-only event pole/motor evidence from G13h.
Do not read response/target/rank/decision values. No owner creation.
"""
from pathlib import Path
import base64,collections,hashlib,json
import numpy as np
from ordered_transition_motor_r19 import PairEvidence,validate_inventory,vec,sha
from chronology_motor_factorial import paired_inventory,assignment
from source_qualified_dedup import source_keys
from source_qualified_dedup_v2 import v2_source_receipt
from source_protocol_common import canonical,require
D=Path(__file__).parent
PIN='82c050345d278c03586a7fd8cb43b1b2f151f31c9493df1ee7dc9721e638368c'

def typed64(z):
 b=base64.b64decode(z['b64'],validate=True);require(z['dtype']=='float32'and z['shape']==[64]and sha(b)==z['sha256'],'exact observed native FP32 64D bytes');vec(b);return b

def extract(path):
 packet=json.loads((D/'R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text());pairs=paired_inventory(packet);sources={r['source_id']:r for x in pairs for r in x};h=hashlib.sha256();start=common=terminal=None;obs={};admit={};natural={}
 with path.open('rb') as f:
  for l in f:
   h.update(l);r=json.loads(l);st=r['stage']
   if st=='start':start=r
   elif st=='common_observed_owner':common=r
   elif st=='terminal':terminal=r
   elif st=='event_observation':
    z=r['receipt'];require(r['source']not in obs and r['protected']['overall']and z['owner_before']==z['owner_after']==start['owner']and z['W_before']==z['W_after']==start['W']and sha(canonical(z).encode())==r['receipt_sha'],'actual source-only retained full typed observation');obs[r['source']]=r
   elif st=='event_admission_write':
    o=obs[r['source']];require(r['event_key']not in admit and r['observation_sha']==o['receipt_sha'] and r['actual_q']==o['receipt']['actual_q']==r['actual_pole_after'] and r['actual_source_sdr']==r['actual_sdr_after'] and r['response_content_ids']==[] and r['authority'] and not r['merged']and r['n_after']==r['n_before']+1,'actual new singleton source-only native memory row with empty response');admit[r['event_key']]=r
   elif st=='panel'and not r['bare']and r['assignment']['native_source_order']and r['assignment']['native_diagonal']:
    k=r['key'];s=sources[k];require(k not in natural and r['proof']['qualified']and r['owner_after']==common['owner']and r['W_after']==common['W']and r['ledger_after']==common['source_fingerprint']['ledger']==common['ledger'],'same exact natural source-only observed owner');a=assignment(s,r['cell']);require(r['assignment']==a and a['native_source_order']and a['native_diagonal'],'actual natural literal source order and native diagonal');keys=source_keys(s);cur=[admit[z]for z in keys];q=[x for x in r['chronology']if x['stage']=='chronology_selected'];m=[x for x in r['motor']if x['stage']=='G13H_factorial_receipt'];require(len(q)==len(m)==1 and q[0]['qualified_source_evidence']and q[0]['rows']==[x['row']for x in cur]and q[0]['selected']==[x['actual_pole_after']for x in cur]and m[0]['current_event_poles']==q[0]['selected']and m[0]['native_proposed_motor']==m[0]['actual_forwarded_motor']==m[0]['current_event_motors'][1],'actual selected genuine event row/identity and actual native motor bytes');pre=[e for e in r['events']if e['stage']=='physical'and e['prep']];require(len(pre)==3 and [x['input']for x in pre]==q[0]['selected']+[m[0]['actual_forwarded_motor']],'actual natural physical event pole and native motor delivery');natural[k]={keys[i]:dict(pole=typed64(q[0]['selected'][i]),motor=typed64(m[0]['current_event_motors'][i]),row=cur[i]['row'],receipt=cur[i]['observation_sha'])for i in (0,1)}
 require(h.hexdigest()==PIN and start['seed']==3669 and terminal['status']=='COMPLETE_READ_ONLY_ORDER_MOTOR_FACTORIAL'and len(obs)==len(admit)==len(natural)==12 and start['W']==common['W']==terminal['W'] and common['owner']==terminal['owner']and common['source_fingerprint']['trace_status']==['missing']*12 and start['targets_supplied']==terminal['targets_supplied']==terminal['source_train_ticks']==0,'exact original complete actual source-only archive scope');audit=json.loads((D/'G13H_3669_V2_AUDIT.json').read_text());require(audit['raw_sha256']==PIN and audit['mechanical_initial_parity'] and audit['original_strict_native_audit']['bad_panels']==[],'exact previous independent source/physical authority audit');out=[]
 for x,y in pairs:
  kx,ky=source_keys(x),source_keys(y);require(kx==ky[::-1] and x['split']==y['split'],'independent exact opposite literal order witness');nx,ny=natural[x['source_id']],natural[y['source_id']];require(nx==ny,'same actual selected event identity pole, native motor, row and source observation bytes across literal order');stable=sorted(kx,key=lambda k:sha(k.encode()));require(v2_source_receipt(x)['source_sha']==x['raw_sha']and v2_source_receipt(y)['source_sha']==y['raw_sha'],'actual exact source parser receipt');raw_ab,raw_ba=(x['raw_sha'],y['raw_sha'])if list(kx)==stable else(y['raw_sha'],x['raw_sha']);require(list(kx)==stable or list(ky)==stable,'stable source order mapping');z=[nx[k]for k in stable];out.append(PairEvidence(str(x['group']),x['split'],common['owner'],common['source_fingerprint']['ledger'],tuple(sha(k.encode())for k in stable),(raw_ab,raw_ba),tuple(v['pole']for v in z),tuple(v['motor']for v in z),tuple(v['row']for v in z),tuple(v['receipt']for v in z)))
 return validate_inventory(out)
