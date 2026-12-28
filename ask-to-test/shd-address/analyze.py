"""Recompute native SHD address uniqueness and actual retrieval at same clock vs same event."""
import collections,gzip,json
from pathlib import Path
p=Path(__file__).parent
rows=[json.loads(l)for l in gzip.open(p/'native-shd.jsonl.gz','rt')]
matched=[json.loads(l)for l in gzip.open(p/'matched-event.jsonl.gz','rt')]
assert rows[-1]['status']==matched[-1]['status']=='completed'
out={'provenance':rows[0],'seeds':{}}
def metrics(q,target_key):
 return {'n':len(q),'top1':sum(bool(r['result']['top_episode_ids'] and r['result']['top_episode_ids'][0]==r[target_key])for r in q),
         'top5':sum(r[target_key]in r['result']['top_episode_ids']for r in q)}
allids=[]
for seed in (1201,1213):
 a=[r for r in rows if r.get('seed')==seed];b=[r for r in matched if r.get('seed')==seed]
 inventory=next(r for r in a if r['stage']=='inventory')
 allids+=inventory['sample_ids']
 cap={r['index']:r for r in a if r['stage']=='capture'}
 stores={r['index']:r for r in a if r['stage']=='native_store'}
 clean={r['index']:r for r in a if r['stage']=='native_query'and r['kind']=='clean'}
 clock={r['index']:r for r in a if r['stage']=='native_query'and r['kind']=='onset_shift'}
 sh={r['index']:r for r in a if r['stage']=='shift_capture'}
 mc={r['index']:r for r in b if r['stage']=='matched_capture'};mq={r['index']:r for r in b if r['stage']=='matched_query'}
 assert set(clock)==set(sh)==set(mc)==set(mq)
 assert len(cap)==80 and len(stores)==64 and len(clean)==80 and len(sh)==16
 storecap=[cap[k]for k in stores]
 raw=collections.Counter(r['observation']['raw_bipolar']['sha']for r in storecap)
 full=collections.Counter(tuple(tuple(v)for v in r['observation']['slots'])for r in storecap)
 raw_ca3_shard=collections.Counter(tuple(r['observation']['slots'][2])for r in storecap)
 assert all([list(c)for c in r['actual_slot_codes']]==cap[k]['observation']['slots'] for k,r in stores.items())
 for k,r in clean.items():
  expected=[s['dht_id']for i,s in stores.items()if cap[i]['observation']['slots']==cap[k]['observation']['slots']]
  assert sorted(expected)==sorted(r['exact_full_slot_matches'])
 assert all(mc[k]['source_bin']==cap[k]['observation']['bin'] and mc[k]['shift_bin']==cap[k]['observation']['bin']+1 and mc[k]['actual_input_event_equal']for k in mc)
 known=[clean[k]for k in stores];novel=[r for k,r in clean.items()if k not in stores]
 summary=next(r for r in a if r['stage']=='seed_summary');ms=next(r for r in b if r['stage']=='seed_summary')
 out['seeds'][str(seed)]={'actual_unique_raw_CA3_bipolar':len(raw),'actual_unique_completed_CA3_bipolar':len({r['observation']['completed_bipolar']['sha']for r in storecap}),
  'raw_CA3_nonunique_records':sum(v for v in raw.values()if v>1),'actual_unique_quantized_CA3_shard':len(raw_ca3_shard),
  'actual_unique_modalities':[len({tuple(r['observation']['slots'][i])for r in storecap})for i in range(4)],
  'actual_unique_full_addresses':len(full),'clean_known':metrics(known,'target_dht_id'),
  'clean_known_full_address_match':sum(r['exact_full_slot_matches']==[r['target_dht_id']]for r in known),
  'clean_known_multi_CA3_shard_matches':sum(len(r['exact_CA3_shard_matches'])>1 for r in known),
  'unstored_neighbor_returned':sum(bool(r['result']['top_episode_ids'])for r in novel),
  'unstored_exact_full_matches':sum(bool(r['exact_full_slot_matches'])for r in novel),
  'unstored_exact_CA3_shard_matches':sum(bool(r['exact_CA3_shard_matches'])for r in novel),
  'unstored_n':len(novel),
  'same_clock_shift':metrics(list(clock.values()),'target_dht_id'),
  'same_clock_chosen_bin_equal_original':sum(sh[k]['observation']['bin']==cap[k]['observation']['bin']for k in sh),
  'same_clock_full_address_equal':sum(sh[k]['observation']['slots']==cap[k]['observation']['slots']for k in sh),
  'matched_relative_event_shift':metrics(list(mq.values()),'target'),
  'matched_event_full_query_receipt_exact':sum(mq[k]['result']==clean[k]['result']for k in mq),
  'matched_event_slot_equal_by_modality':[sum(r['same_original_slots_by_modality'][i]for r in mq.values())for i in range(4)],
  'matched_event_actual_raw_hash_equal':{k:sum(r['observation'][k]['sha']==cap[i]['observation'][k]['sha']for i,r in mc.items())for k in ('ec','dg','ca3','raw_ca3','context')},
  'native_local_ticks':summary['actual_native_local_ticks'],'matched_event_extra_local_ticks':ms['actual_native_local_ticks'],
  'native_source_event_mass':summary['presented_original_event_mass'],'matched_event_extra_event_mass':sum(cap[k]['events']for k in mc),
  'max_FP32_encoded_mass_reduction_difference':max(r['FP32_encoding_reduction_max_abs']for r in sh.values())}
assert len(allids)==len(set(allids))==160
print(json.dumps(out,indent=2))
