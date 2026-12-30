#!/usr/bin/env python3
"""Additive forensic audit of initial G13h live tuple-vs-JSON list guard refusal.
No qualification relaxation, crossed effect, or native owner.
"""
import argparse,collections,copy,hashlib,json
from pathlib import Path
from audit_g13h_factorial_native import D,PACKET,SEED,INPUT_MODE,qualify_panel,feature_panel,diag_source_cell,paired_inventory,audit_memory,qualify_event,filter_audit,inventory,signature,require,canonical

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();b=collections.defaultdict(list);n=0
 with a.raw.open('rb') as f:
  for l in f:h.update(l);n+=1;r=json.loads(l);b[r['stage']].append(r)
 s=b['start'][0];t=b['terminal'][-1];packet=json.loads(PACKET.read_text());sources={r['source_id']:r for r in packet['rows']};pairs=paired_inventory(packet);ev={r['source']:r for r in inventory(packet)};require(s['seed']==SEED and t['status']=='ABSTAIN_NATURAL_SOURCE_OR_PARITY' and t['targets_supplied']==t['source_train_ticks']==0 and not t['release_permitted'] and not b['cell_terminal'],'actual original natural guard refusal, no crossed cells, no write')
 obs={}
 for r in b['event_observation']:
  src=ev[r['source']];v=r['receipt'];o=qualify_event(src,v['actual_ids'],v['actual_canonical'],v['actual_events'],v['start_tick'],v['end_tick'],v['owner_before'],v['owner_after'],v['W_before'],v['W_after']);require(o is not None and o.receipt_sha==r['receipt_sha'] and o.protected_receipt['overall']and o.protected_receipt==r['protected']and v['owner_before']==s['owner']and v['W_before']==s['W'],'actual full typed source observation');filter_audit(sources[src['parent_source']],src,INPUT_MODE,r['filter'],v['actual_events']);obs[r['source']]=o
 ct=b['common_observed_owner'][0];ledger=audit_memory(s,ct,b['event_admission_write'],obs);row={r['row']:r['actual_pole_after']for r in b['event_admission_write']};require(len(obs)==len(row)==len(ledger.rows)==12 and ct['W']==s['W'] and ct['tick']==s['tick']==0 and ct['source_fingerprint']['trace_status']==['missing']*12 and t['owner']==ct['owner'] and t['W']==ct['W']and t['source_fingerprint']==ct['source_fingerprint'],'actual exact current observed source-only common owner restored at terminal')
 rows=[];bare={};hooked={}
 for r in b['panel']:
  k=r['key'];src=sources[k];require(r['cell']==diag_source_cell(src) and r['owner_after']==ct['owner']and r['W_after']==ct['W']and r['source_fingerprint_after']==ct['source_fingerprint']and r['ledger_after']==ledger.sha()and signature(r)==r['parity_sha'],'actual native natural baseline exact owner/source/diagonal read');filter_audit(src,None,INPUT_MODE,r['filter'],r['events']);recorded=r['proof'];normalized=qualify_panel(r,src,ledger,row);feature=feature_panel(r);require(normalized['qualified'],'actual complete JSON receipt exact original native motor/source/physical independent join')
  if r['bare']:
   require(recorded==normalized,'actual bare native diagonal accepted');bare[k]=r
  else:
   # Reconstruct the one live Python container type using the unmodified
   # original component source (`seen.append((...,...))`), not any tensor bytes.
   live=copy.deepcopy(r);m=[x for x in live['motor']if x['stage']=='G13H_factorial_receipt'];require(len(m)==1 and len(m[0]['original_and_forwarded'])==3 and all(type(z)is list and len(z)==2 for z in m[0]['original_and_forwarded']),'actual JSON-normalized original live tuple receipts');m[0]['original_and_forwarded']=[tuple(z)for z in m[0]['original_and_forwarded']];again=qualify_panel(live,src,ledger,row);require(again==recorded==dict(qualified=False,reason='exact forwarded versus original physical cap and immutable source join'),'exact original live tuple-only guard refusal reproduced');hooked[k]=r
  rows.append(dict(source=k,bare=r['bare'],original_recorded_qualified=recorded['qualified'],original_recorded_reason=recorded.get('reason'),json_replay_exact_qualification=normalized['qualified'],read_eventful=feature['event'],physical_ticks=feature['ticks'],full_scores=feature['all_ranks'],original_motor=normalized['native_proposed_motor'],actual_forwarded_motor=normalized['motor'],actual_pole_sha=normalized['ordered_poles'],decoder_sha=normalized['decoder']))
 require(len(rows)==14 and len(bare)==2 and len(hooked)==12 and all(bare[k]['parity_sha']==hooked[k]['parity_sha']for k in bare),'all actual native diagonal bare parity exact despite live receipt type refusal')
 rawgate=b['natural_source_gate'][0];require(not rawgate['qualified'] and rawgate['actual_natural_panels']==12 and rawgate['actual_qualified_natural']==0,'original live strict gate refusal preserved')
 out=dict(raw_sha256=h.hexdigest(),raw_lines=n,terminal=t['status'],actual_source_observations=12,actual_source_memory_writes=12,actual_native_baseline_panels=len(rows),actual_original_recorded_qualified=sum(x['original_recorded_qualified']for x in rows),actual_json_exact_physical_qualifications=sum(x['json_replay_exact_qualification']for x in rows),actual_live_tuple_refusal_reproduced=12,bare_diagonal_signature_exact=2,actual_eventful_first=sum(x['read_eventful']for x in rows),native_eval_ticks=sum(x['physical_ticks']for x in rows),full_score_arrays=sum(x['full_scores']for x in rows),rows=rows,original_guard_unchanged=True,claim_boundary='Mechanical Python live tuple-vs-list container mismatch only. Original strict refusal preserved; no crossed factorial cells, no causal or learning claim. JSON replay verifies actual native natural baseline, not original live gate promotion.')
 a.out.write_text(canonical(out)+'\n');print(canonical({k:v for k,v in out.items()if k!='rows'}))
if __name__=='__main__':main()
