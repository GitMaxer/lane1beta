"""Separate historical exact-parity audit: do not weaken the V667 verifier."""
import json
from pathlib import Path
base=Path(__file__).resolve().parent
new=json.loads((base/'seed-6661.json').read_text());result={}
for history in ('native_source_behavior_canary_v667','native_stop_owner_crossover_v668'):
    old=json.loads((base.parent/history/'seed-6661.json').read_text());a=dict(pair_receipts_exact=new['pair_receipts']==old['pair_receipts'],same_replay_ticks=new['candidate_replay_ticks']==old['candidate_replay_ticks'],same_updates=new['actual_updates']==old['actual_updates'],source={},behavior={})
    for key in ('fit','pre','original'):
        m=new['capture'][key];q=old['capture'][key]
        a['source'][key]=dict(whole_owner_exact=m['pins']['owner']==q['pins']['owner'],weights_exact=m['pins']['weights']==q['pins']['weights'],memory_exact=m['pins']['source']==q['pins']['source'],features_exact=m['archive']['feature_matrix_sha256']==q['archive']['feature_matrix_sha256'],labels_exact=m['archive']['labels_sha256']==q['archive']['labels_sha256'],keys_exact=m['keys']==q['keys'],gaps_exact=all(m[k]==q[k] for k in ('content','role')),max_content_delta=max(abs(x-y) for x,y in zip(m['content'],q['content'],strict=True)),max_role_delta=max(abs(x-y) for x,y in zip(m['role'],q['role'],strict=True)),raw_except_prefill_exact=[{k:v for k,v in r.items() if k!='prefill_sha256'} for r in m['receipts']]==[{k:v for k,v in r.items() if k!='prefill_sha256'} for r in q['receipts']])
    for key in ('pre','candidate'):
        a['behavior'][key]={}
        for g in ('K','R','T','U'):
            x=new['behavior'][key]['reports'][g];y=old['behavior'][key]['reports'][g]
            a['behavior'][key][g]=dict(raw_exact=x['rows']==y['rows'],surface_exact=[r['observed_output'] for r in x['rows']]==[r['observed_output'] for r in y['rows']],counts_exact=all(x[k]==y[k] for k in ('completed_correct','immediate_eos','learned_eos','content_exact','physical_ticks')))
    result[history]=a
print(json.dumps(result,indent=2))
