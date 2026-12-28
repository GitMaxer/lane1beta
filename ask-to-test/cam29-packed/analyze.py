"""Recompute exact behavior and actual resident storage accounting."""
import gzip,json
from pathlib import Path
p=Path(__file__).parent
out={}
for mode in ('interleaved','contiguous'):
    d=json.load(gzip.open(p/f'fresh-{mode}.json.gz','rt'))
    rows=d['fixtures'];assert [r['seed']for r in rows]==[61,67,73]
    result={'seeds':[r['seed']for r in rows],'fixtures':[]}
    for r in rows:
        a,b=r['native_dense'],r['native_packed'];s=r['storage']
        assert a==b and r['exact_match']
        assert a['final_bank_sha256']==s['exact_sha256']
        assert s['packed_tensor_payload_bytes']==sum(s['packed_codec_payload_bytes'].values())
        assert s['tensor_objects']==sum(s['packed_codec_counts'].values())
        assert s['dense_tensor_objects_still_live']==0
        assert len(a['physical'])==48 and len(b['physical'])==48 and a['swr']['swr_gate_open']
        for k,rp in enumerate(a['physical']):
            if k:assert rp['tick']==a['physical'][k-1]['tick']+1
        z={'seed':r['seed'],'records':s['records'],'storage':s,'graph_reads_per_arm':len(a['graph']),
           'physical_ticks_per_arm':len(a['physical']),'actual_swr_per_arm':1,'actual_replayed_indices':a['swr']['replayed'],
           'actual_transition_eligible':a['transitions']['eligible'],'actual_transition_accepted':a['transitions']['accepted'],
           'actual_apical_updates':a['apical_stats']['apical_replay_updates'],'row_materializations_in_packed_exercise':r['materialized_rows'],
           'dense_seconds':r['dense_seconds'],'packed_seconds':r['packed_seconds'],'pack_seconds':r['pack_seconds']}
        if mode=='contiguous':
            assert a['pre_sequence_sha256']!=a['sequence_sha256'] and a['pre_apical_sha256']!=a['apical_sha256']
            assert a['transitions']['eligible']==a['transitions']['accepted']==3
            z['interface']=r['interface'];z['sequence_changed']=True;z['apical_changed']=True
        result['fixtures'].append(z)
    total={k:sum(r['storage'][k] for r in result['fixtures']) for k in ('dense_tensor_storage_bytes','packed_tensor_payload_bytes','dense_tree_accounted_bytes','packed_tree_accounted_bytes','tensor_objects','dense_tensor_objects_still_live','records')}
    total.update({k:sum(r[k]for r in result['fixtures'])for k in ('graph_reads_per_arm','physical_ticks_per_arm','actual_swr_per_arm','actual_transition_eligible','actual_transition_accepted','actual_apical_updates','row_materializations_in_packed_exercise')})
    total['tensor_payload_saving']=1-total['packed_tensor_payload_bytes']/total['dense_tensor_storage_bytes']
    total['accounted_tree_saving']=1-total['packed_tree_accounted_bytes']/total['dense_tree_accounted_bytes']
    result['totals']=total
    out[mode]=result
codec=[json.loads(l)for l in open(p/'codec-boundary.jsonl')]
assert all(x['raw_sha256']==x['decoded_sha256'] and x['exact'] for x in codec if x['stage']=='roundtrip')
assert all(x['refused']for x in codec if x['stage']=='malformed')
out['codec']={'exact_logical_bytes':sum(x['stage']=='roundtrip'for x in codec),'malformed_refused':sum(x['stage']=='malformed'for x in codec),'padding_logical_same':next(x['same_logical_bytes']for x in codec if x['stage']=='padding')}
print(json.dumps(out,indent=2))
