"""Independent source-only R20 evidence join and read-only physical comparison."""
from __future__ import annotations
import base64,dataclasses,math
import numpy as np
import torch
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import tensor
from chronology_motor_factorial import native_motor
from source_qualified_dedup import source_keys
from source_qualified_dedup_v2 import v2_source_receipt
from audit_g13h_factorial_native import qualify_panel,feature_panel,diag_source_cell,singleton,relative,decode
from ordered_transition_motor_r19 import PairEvidence,validate_inventory,geometry,metrics
from repeated_transition_scope_r20 import ARMS,arm_plan

def typed_bytes(z):
 a=decode(z);require(a.dtype==torch.float32 and a.shape==(64,),'actual native FP32 64D receipt');return np.asarray(a.numpy(),dtype='<f4').tobytes()

def natural_cell(r,source,ledger,row_vectors):
 require(r['arm'] in ('native','parity') and r['cell']==diag_source_cell(source),'actual natural source order and native last motor');p=qualify_panel(r,source,ledger,row_vectors);require(p['qualified'],'actual complete typed source route and physical native chronology: '+p.get('reason',''));f=feature_panel(r);sel=singleton(r['chronology'],'chronology_selected');phys=[x for x in r['events']if x['stage']=='physical'and x['prep']];keys=tuple(sha(k.encode())for k in source_keys(source));rows=tuple(sel['rows']);poles=tuple(typed_bytes(z)for z in sel['selected']);motors=tuple(np.asarray(native_motor(decode(z)).numpy(),dtype='<f4').tobytes()for z in sel['selected']);require(len(phys)==3 and tuple(typed_bytes(x['input'])for x in phys)==poles+(motors[1],),'actual physical ordered native motor witness');return dict(proof=p,feature=f,keys=keys,rows=rows,poles=poles,motors=motors,receipt=sha(canonical(dict(source=source['raw_sha'],selected=sel,physical=phys)).encode()))

def pair_evidence(group,views,observed,admitted,owner,ledger_sha):
 require(len(views)==4 and all(int(s['group'])==group for s in views),'fixed four literal views per group');ordered=sorted(views,key=lambda r:tuple(r['bits']));a,b,c,d=ordered;require([x['bits']for x in ordered]==[[0,0,0],[0,1,0],[1,0,0],[1,1,0]],'exact reverse+paraphrase view coverage');natural=[observed[x['source_id']]for x in ordered];stable=tuple(sorted(natural[0]['keys']));maps=[]
 for n in natural:
  require(n['keys']==stable or n['keys']==stable[::-1],'literal same two source identities');m={k:(n['rows'][i],n['poles'][i],n['motors'][i])for i,k in enumerate(n['keys'])};maps.append(m)
 require(all(m==maps[0]for m in maps),'actual same source rows/poles/motors for both orders and paraphrases');require(natural[0]['keys']==natural[1]['keys']==natural[2]['keys'][::-1]==natural[3]['keys'][::-1],'actual ordered source event identity reversal');raw=(a['raw_sha'],c['raw_sha'])if natural[0]['keys']==stable else(c['raw_sha'],a['raw_sha']);m=maps[0];receipt=[]
 for k in stable:
  w=admitted[k];require(w['authority']and not w['merged']and w['row']==m[k][0]and typed_bytes(w['actual_pole_after'])==m[k][1]and w['response_content_ids']==[],'actual unique source-only memory writer row and observed event receipt');receipt.append(w['observation_sha'])
 return PairEvidence(f'g{group:02d}',a['split'],owner,ledger_sha,stable,raw,tuple(m[k][1]for k in stable),tuple(m[k][2]for k in stable),tuple(m[k][0]for k in stable),tuple(receipt))

def calibration_receipt(cal):
 cal.verify();return dict(payload=cal.payload(),pin=cal.pin,model_factors=[dict(rank=x.rank,left=x.left.hex(),right=x.right.hex(),fit_groups=x.fit_groups,fit_evidence=x.fit_evidence,deranged=x.deranged,cap=x.cap,digest=x.digest)for p in cal.models for x in p])

def pair_receipt(p):
 return dict(group=p.group,split=p.split,owner_sha=p.owner_sha,ledger_sha=p.ledger_sha,keys=p.keys,raw_sources=p.raw_sources,poles=[x.hex()for x in p.poles],motors=[x.hex()for x in p.motors],rows=p.rows,observation_receipts=p.observation_receipts,digest=p.digest)

def candidate_cell(r,base,source,pair,cal,baseline):
 arm=r['arm'];require(arm in ARMS and r['key']==base['key']==source['source_id']and r['source_sha']==base['source_sha']==source['raw_sha']and r['targets_supplied']==base['targets_supplied']==0,'same exact held literal source, independent native arm');keys,ordinal,z,g=arm_plan(source,pair,cal,arm);require(r['cell']==base['cell']==diag_source_cell(source) and not r['bare'] and base['bare'],'same literal natural event order');require(r['owner_after']==base['owner_after']and r['W_after']==base['W_after']and r['ledger_after']==base['ledger_after']and r['source_fingerprint_after']==base['source_fingerprint_after'],'same exact restored actual owner/W/source bank');
 # Compare complete unchanged source cleanup and selected/prepared proposed
 # original tensors. Actual third input is validated independently below.
 for stage in ('g13c_v2_source_span','chronology_selected','chronology_prepared','chronology_decoder'):
  require(singleton(r['chronology'],stage)==singleton(base['chronology'],stage),'exact unchanged source route '+stage)
 require([(x['position'],x['actual_input'])for x in r['chronology']if x['stage']=='chronology_actual_prep_step']==[(x['position'],x['actual_input'])for x in base['chronology']if x['stage']=='chronology_actual_prep_step'] and r['prep_options']==base['prep_options'],'exact proposed native prep args/poles/decoder and unchanged concepts (third actual output may differ)');require([x for x in r['chronology']if x['stage']=='chronology_clause_cleanup']==[x for x in base['chronology']if x['stage']=='chronology_clause_cleanup'],'exact actual source cleanup rows');sel=singleton(r['chronology'],'chronology_selected');m=singleton(r['motor'],'r20_motor_receipt');fw=[x for x in r['motor']if x['stage']=='r20_actual_forwarded_step'];phys=[x for x in r['events']if x['stage']=='physical'and x['prep']];old=[x for x in base['events']if x['stage']=='physical'and x['prep']];require(len(phys)==len(old)==len(fw)==3 and [x['position']for x in fw]==[0,1,2]and all(x['arm']==arm for x in fw),'actual three-step physical/control receipt');require(phys[:2]==old[:2] and [x['original']for x in fw]==[x['input']for x in old]and [x['forwarded']for x in fw]==[x['input']for x in phys] and typed_bytes(phys[-1]['input'])==z,'unchanged first two full physical frames, exactly forwarded third motor');require(m['source']==source['source_id']and m['source_sha']==source['raw_sha']and m['pair_digest']==pair.digest and m['calibration_pin']==cal.pin and m['rows']==sel['rows']and m['geometry']==g[arm] and m['ordinal']==ordinal and m['writer']is False and m['decoder_sum_modified']is False and m['proposed_and_forwarded']==[[x['original'],x['forwarded']]for x in fw]and m['original_motor']==old[-1]['input']and m['forwarded_motor']==phys[-1]['input'],'exact represented candidate motor and actual physical boundary');dec=singleton(r['chronology'],'chronology_decoder');require(dec['native']==dec['actual']and not dec['modified']and all(x['q']==dec['actual']for x in r['events']if x['stage']=='decoder_component'),'actual decoder q remains unchanged');f=feature_panel(r);b=baseline['feature'];return dict(feature=f,diagnostic=dict(source=source['source_id'],arm=arm,qualified=True,both_eventful=f['event']and b['event'],same_first_two_physical=True,same_native_decoder=True,motor_changed=m['original_motor']!=m['forwarded_motor'],read_relative_l2=relative(f['read'],b['read'])if f['event']and b['event']else None,score_relative_l2=relative(f['score'],b['score']),same_score=f['score_sha']==b['score_sha'],same_decision=f['decisions']==b['decisions']))

def read_margins(views,features):
 rows=sorted(views,key=lambda x:tuple(x['bits']));v=[features[x['source_id']]for x in rows];require([x['bits']for x in rows]==[[0,0,0],[0,1,0],[1,0,0],[1,1,0]],'fixed four view metric');
 if not all(x['event']for x in v):return dict(all_eventful=False,margin=None)
 p=[relative(v[i]['read'],v[j]['read'])for i,j in ((0,1),(2,3))];o=[relative(v[i]['read'],v[j]['read'])for i,j in ((0,2),(1,3))];require(all(x is not None for x in p+o),'nonzero native committed read vectors');return dict(all_eventful=True,paraphrase_distance=p,order_distance=o,margin=min(o)-max(p))
