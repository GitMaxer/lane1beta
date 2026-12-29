"""Read-only full natural refusal-prefix STOP diagnostics, historical replay parity."""
import collections,json
from pathlib import Path
base=Path(__file__).resolve().parent
out={}
for seed in ('6701','6741'):
    d=json.loads((base/f'seed-{seed}.json').read_text());cell=d['refined_study']['cells']['aligned_refined__refined'];gout={}
    for g,r in cell['reports'].items():
        rows=[]
        for row,obs in zip(r['rows'],cell['reads'][g],strict=True):
            if not row['native_surface_verified']:raise ValueError('unqualified actual free output')
            for z in obs:
                if z['prefix']==[314,836,470,760,13] and z['eventful']:
                    rows.append(dict(case=row['case_id'],winner=z['parts']['winner'],eos_vs_best_content=z['tracked']['50256']['versus_content'],position=z['position'],actual_finish=row['finish_reason'],native_completed_correct=row['completed_correct']))
        gout[g]=dict(finish_reasons=dict(collections.Counter(v['finish_reason'] for v in r['rows'])),full_natural_refusal_prefix_reads=rows)
    a=d['arms']['aligned_refined'];out[seed]=dict(groups=gout,lost_source_positions=[r for r in a['source_gate']['rows'] if r['protected'] and not r['retained']])
old=json.loads((base.parent/'native_source_availability_cue_v673'/'seed-6701.json').read_text());new=json.loads((base/'seed-6701.json').read_text());x=old['arms']['aligned_control'];y=new['arms']['aligned_refined'];out['archived_original_replay']=dict(weights_exact=x['pins']['weights']==y['pins']['weights'],memory_exact=x['pins']['source']==y['pins']['source'],local_receipts_exact=x['local_receipts']==y['local_receipts'],pair_receipts_exact=x['pair_receipts']==y['pair_receipts'],ticks_equal=x['replay_ticks']==y['replay_ticks'],updates_equal=x['actual_updates']==y['actual_updates'])
print(json.dumps(out,indent=2))
