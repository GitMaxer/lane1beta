#!/usr/bin/env python3
"""Independent exact R20 source/admission/stage/model/motor/physical replay, no owner."""
from __future__ import annotations
import argparse,collections,hashlib,json
from pathlib import Path
import torch
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import digest
from event_only_admission import qualify_event,decode64,decode_tensor,EventLedger
from audit_g13d_native import filter_audit
from audit_g13h_factorial_native import feature_panel
from run_g13_chronology_native import signature
from repeated_transition_source_r20 import SEED,inventory
from repeated_transition_evidence_r20 import natural_cell,pair_evidence,pair_receipt,calibration_receipt,candidate_cell,read_margins
from repeated_transition_scope_r20 import ARMS
from ordered_transition_motor_r19 import calibrate,validate_inventory,geometry,metrics
D=Path(__file__).parent;PACKET=D/'R20_REPEATED_TRANSITION_SOURCE.json';MODE='full_descriptive'

def same(a,b):return canonical(a)==canonical(b)
def memory24(start,common,writes,obs,*,expected=24):
 """Independent native source-only CA3 append/merge and SDR receipt replay.
 No call into the actual writer, no fabricated row or observation.
 """
 A=decode_tensor(start['initial_memory']['w_ca3_attractors']);S=decode_tensor(start['initial_memory']['w_ca3_sdr']);sal=decode_tensor(start['initial_memory']['w_ca3_salience']);usage=decode_tensor(start['initial_memory']['sdr_column_usage']);ledger=EventLedger();require(len(writes)==len(obs)==expected,'fixed source-only admission dose')
 for i,(r,o)in enumerate(zip(writes,obs.values()),1):
  q=decode64(r['actual_q']);sd=decode_tensor(r['actual_source_sdr']);require(r['step']==i and r['source']==o.source['source']and r['observation_sha']==o.receipt_sha and torch.equal(q,o.actual_q)and r['stimulus_ids']==list(o.actual_retained)and r['response_content_ids']==[]and r['f_mod']==1. and r['language_unchanged']==start['initial_language'],'exact observed source-only write no trace or language W');expect=torch.zeros(2048,dtype=torch.float32)
  for tid in o.actual_retained:
   for j in ((tid*2654435761)%2048,(tid*1597334677+31)%2048,(tid*381271489+97)%2048):expect[j]=1.
  require(torch.equal(sd,expect),'exact native SDR source-only (empty response)');before=dict(w_ca3_attractors=digest(A),w_ca3_sdr=digest(S),w_ca3_salience=digest(sal),sdr_column_usage=digest(usage));require(before==r['before']and len(A)==r['n_before'],'exact native memory write chain');usage=usage+(sd>0).float()*.25;n=len(A)
  if n==0:idx=0;A=q[None].clone();S=sd[None].clone();sal=torch.tensor([1.],dtype=torch.float32)
  else:
   mx,mi=torch.max(A@q,dim=0);idx=int(mi)
   if float(mx)>=.985:S[idx]=torch.max(S[idx],sd);sal[idx]=max(float(sal[idx]),1.)
   else:idx=n;A=torch.cat((A,q[None]),dim=0);S=torch.cat((S,sd[None]),dim=0);sal=torch.cat((sal,torch.tensor([1.],dtype=torch.float32)),dim=0)
  require(r['row']==idx and r['n_after']==len(A)and r['merged']==(n==len(A))and torch.equal(A[idx],decode64(r['actual_pole_after']))and torch.equal(S[idx],decode_tensor(r['actual_sdr_after'])),'independent exact native natural row add/merge');after=dict(w_ca3_attractors=digest(A),w_ca3_sdr=digest(S),w_ca3_salience=digest(sal),sdr_column_usage=digest(usage));require(after==r['after'],'exact native memory after');ledger.register(idx,o);require(ledger.sha()==r['ledger_sha']and ledger.authority(idx,o.source['event_key'])==r['authority'],'exact live source ledger authority');
 require(common['writes']==expected and common['actual_rows']==len(A)and common['ledger']==ledger.sha()and common['source_fingerprint']['ledger']==ledger.sha()and common['source_fingerprint']['trace_status']==['missing']*len(A)and common['language_unchanged']==start['initial_language'] and common['W']==start['W'] and common['tick']==start['tick']==0,'exact common source observation owner and no native language update');mem=common['source_fingerprint']['memory']
 for k,v in (('w_ca3_attractors',A),('w_ca3_sdr',S),('w_ca3_salience',sal),('sdr_column_usage',usage)):require(mem[k]['sha256']==digest(v) and mem[k]['shape']==list(v.shape)and mem[k]['dtype']==str(v.dtype),'exact typed native source bank and ledger')
 return ledger

def audit(raw):
 packet=json.loads(PACKET.read_text());groups,events=inventory(packet);rows=packet['rows'];sources={r['source_id']:r for r in rows};evmap={e['source']:e for e in events};h=hashlib.sha256();counts=collections.Counter();start=common=ledger=cal=terminal=None;obs={};writes=[];native={};rawheld={};parity={};parity_sha={};all_native_sha={};pairs={};held_geo={};bad=[];candidate_features=collections.defaultdict(dict);pending={};diags=[];fit_gate=held_gate=motor_gate=None;ticks=scores=0;seen_held_panels=0;row_vectors={};admitted={}
 with raw.open('rb') as f:
  for l in f:
   h.update(l);r=json.loads(l);st=r['stage'];counts[st]+=1
   if st=='start':start=r;require(r['seed']==SEED and r['groups']==groups and r['event_sources']==events and r['source_ids']==[x['source_id']for x in rows]and r['sidecar']==sha(PACKET.read_bytes()) and r['targets_supplied']==0,'fixed exact R20 source-only start')
   elif st=='event_observation':
    z=r['receipt'];s=evmap[r['source']];o=qualify_event(s,z['actual_ids'],z['actual_canonical'],z['actual_events'],z['start_tick'],z['end_tick'],z['owner_before'],z['owner_after'],z['W_before'],z['W_after']);require(o is not None and r['source']not in obs and o.receipt_sha==r['receipt_sha'] and o.protected_receipt==r['protected']and z['owner_before']==start['owner']and z['W_before']==start['W'],'independent exact actual native source-only observation');filter_audit(sources[s['parent_source']],s,MODE,r['filter'],z['actual_events']);obs[r['source']]=o
   elif st=='event_admission_write':writes.append(r)
   elif st=='common_observed_owner':
    common=r;ledger=memory24(start,common,writes,obs);row_vectors={w['row']:w['actual_pole_after']for w in writes};admitted={sha(w['event_key'].encode()):w for w in writes}
   elif st=='panel':
    k=r['key'];s=sources[k];arm=r['arm'];require(common and r['owner_after']==common['owner']and r['W_after']==common['W']and r['ledger_after']==common['ledger']==ledger.sha()and r['source_fingerprint_after']==common['source_fingerprint']and r['parity_sha']==signature(r),'exact restored common source owner and raw native signature');filter_audit(s,None,MODE,r['filter'],r['events']);ft=feature_panel(r);ticks+=ft['ticks'];scores+=ft['all_ranks'];require(r['targets_supplied']==0,'no targets supplied to free native read')
    if arm in ('native','parity'):
     if s['split']=='heldout':require(cal is not None and arm=='native','untouched held native source panel before calibration freeze prohibited');seen_held_panels+=1
     if arm=='native':
      require(k not in all_native_sha,'exact unique natural source panel');all_native_sha[k]=r['parity_sha']
      try:native[k]=natural_cell(r,s,ledger,row_vectors)
      except(RuntimeError,ValueError,TypeError,KeyError,IndexError)as e:bad.append(dict(source=k,reason=str(e)))
      if s['split']=='heldout'and k in native:rawheld[k]=r
     else:
      require(s['split']=='fit'and k in all_native_sha and k not in parity,'exact fit-only natural parity control');good=False
      try:natural_cell(r,s,ledger,row_vectors);good=k in native and r['parity_sha']==all_native_sha[k]
      except(RuntimeError,ValueError,TypeError,KeyError,IndexError)as e:bad.append(dict(source=k,reason=str(e)))
      parity[k]=good
    else:
     require(arm in ARMS and motor_gate is True and s['split']=='heldout'and k not in candidate_features[arm]and k in rawheld,'no adaptive/other treatment before complete independent gate');v=candidate_cell(r,rawheld[k],s,pairs[s['group']],cal,native[k]);candidate_features[arm][k]=v['feature'];pending[(arm,k)]=v['diagnostic']
   elif st=='fit_cal_native_gate':
    fit_gate=not bad and len(parity)==2 and all(parity.values())and len(native)==32 and all(v['feature']['event']for v in native.values());require(not seen_held_panels and r['qualified']==fit_gate and r['parity']==parity and r['qualified_sources']==len(native)and r['bad']==bad,'independent exact pre-held source native gate')
   elif st=='pair_evidence':
    z=r['receipt'];g=int(z['group'][1:]);require(g not in pairs and ((g<8 and fit_gate is True and cal is None and not seen_held_panels)or(g>=8 and held_gate is True and cal is not None)),'strict independent source group chronology stage');p=pair_evidence(g,[s for s in rows if s['group']==g],native,admitted,common['owner'],ledger.sha());require(same(pair_receipt(p),z),'exact source-only pair receipt rederived');pairs[g]=p
   elif st=='calibration_frozen':
    require(fit_gate is True and set(pairs)==set(range(8))and not seen_held_panels and r['held_source_panels_seen']==0,'only independently qualified exact FIT/CAL source groups before held reads');cal=calibrate(tuple(pairs[g]for g in range(4)),tuple(pairs[g]for g in range(4,8)));require(same(calibration_receipt(cal),r['receipt']),'exact independently rederived immutable FIT-only model factors/CAL gate')
   elif st=='held_native_gate':
    held_gate=not bad and len(native)==48 and all(v['feature']['event']for v in native.values());require(cal is not None and seen_held_panels==16 and r['qualified']==held_gate and r['qualified_sources']==len(native)and r['bad']==bad,'independent exact held native source qualification')
   elif st=='held_geometry':
    g=r['group'];require(g in range(8,12)and g in pairs and g not in held_geo,'exact disjoint held geometry');p=pairs[g];held_geo[g]=geometry(cal,p);require(same(held_geo[g],r['geometry'])and same(r['metrics'],[dict(rank=x.rank,adaptive=metrics(x,p),deranged=metrics(y,p))for x,y in cal.models]),'independent exact held geometry/matched sham and predictive metrics')
   elif st=='motor_activation_gate':
    require(set(pairs)==set(range(12))and set(held_geo)==set(range(8,12)),'all independent source groups');validate_inventory(tuple(pairs[g]for g in range(12)));motor_gate=cal.accepted and all(z['adaptive_activated']and all(z[k]is not None for k in ARMS)for z in held_geo.values());require(r['qualified']==motor_gate and r['calibration_accepted']==cal.accepted and r['all_held_shams_complete']==all(z['adaptive_activated']for z in held_geo.values()),'no partial adaptive/sham activation')
   elif st=='candidate_physical_audit':
    k=(r['arm'],r['source']);require(k in pending and same({a:b for a,b in r.items()if a!='stage'},pending.pop(k)),'exact independent candidate physical diagnostic');diags.append(r)
   elif st=='terminal':terminal=r
 require(start and terminal and terminal['seed']==SEED and terminal['targets_supplied']==terminal['source_train_ticks']==0 and terminal['release_permitted']is False and not pending,'exact complete native source-only terminal, no training or release');status=terminal['status'];margins=[]
 if status=='ABSTAIN_NOT_PRISTINE_EMPTY':require(start['actual_native_ca3_rows']>0 and not writes and not all_native_sha,'proper pristine refusal')
 elif status=='ABSTAIN_FULL_TYPED_SOURCE':require((len(obs)<24 or not all(o.protected_receipt['overall']for o in obs.values()))and not writes and not all_native_sha,'proper observed typed source refusal')
 elif status=='ABSTAIN_UNIQUE_SOURCE_ROWS':require(common and (len(row_vectors)!=24 or not all(w['authority']and not w['merged']for w in writes))and not all_native_sha,'proper merged/ambiguous row abstention')
 elif status=='ABSTAIN_FIT_CAL_NATIVE_AUTHORITY':require(fit_gate is False and cal is None and not seen_held_panels,'proper preheld authority refusal')
 elif status=='ABSTAIN_HELD_NATIVE_AUTHORITY':require(held_gate is False and cal is not None and motor_gate is None and not candidate_features,'proper held authority refusal')
 elif status=='ABSTAIN_ADAPTIVE_MOTOR':require(motor_gate is False and not candidate_features,'proper independent predictive/sham abstention')
 elif status=='COMPLETE_READ_ONLY_TRAJECTORY_MOTOR':
  require(motor_gate is True and len(diags)==64 and set(candidate_features)==set(ARMS)and all(set(v)==set(rawheld)for v in candidate_features.values()),'exact complete same held source all arms');features=dict(candidate_features,native={k:v['feature']for k,v in native.items()if k in rawheld})
  for g in range(8,12):
   m={arm:read_margins([s for s in rows if s['group']==g],f)for arm,f in features.items()};valid=all(v['all_eventful']for v in m.values());qualified=valid and all(m['adaptive']['margin']>=m[k]['margin']+.01 for k in('native','fixed','deranged','strong_sham'));margins.append(dict(group=g,margins=m,qualified=qualified))
  require(same(terminal['groups'],margins)and terminal['candidate_panels']==64 and terminal['all_held_native_margin_gate']==all(x['qualified']for x in margins),'independently exact committed-read order/paraphrase margin with controls')
 else:raise RuntimeError('unrecognized complete native terminal')
 if common:require(all(terminal[k]==common[k]for k in('owner','W','tick','source_fingerprint')),'exact terminal common restored source owner')
 return dict(raw_sha256=h.hexdigest(),terminal=terminal,stages=dict(counts),observations=len(obs),writes=len(writes),actual_unique_rows=len(row_vectors),free_panels=sum(counts[k]for k in('panel',)),candidate_panels=len(diags),physical_eval_ticks=ticks,full_score_arrays=scores,fit_cal_gate=fit_gate,held_gate=held_gate,calibration_accepted=None if cal is None else cal.accepted,motor_gate=motor_gate,calibration=None if cal is None else calibration_receipt(cal),held_geometry=held_geo,authority_failures=bad,read_margins=margins,scope='actual source-only CA3 admission + held read-only native chronology; no language acquisition, no target, no efficacy or semantic generalization from geometry alone')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();torch.set_num_threads(1);z=audit(a.raw);a.out.write_text(canonical(z)+'\n');print({k:v for k,v in z.items()if k not in ('calibration','held_geometry','terminal')},z['terminal']['status'])
