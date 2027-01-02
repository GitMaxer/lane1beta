"""Reproducible summary of N2 physical comparisons; no semantic rubric."""
from __future__ import annotations

import gzip, json, math
from pathlib import Path
from statistics import median


def summarize(r):
    p=[q for x in r['rows'] for q in x.get('panels',())]
    valid=[(q,k,v) for q in p for k,v in q['compare']['matched'].items() if k!='stock'
           and v['dose_parity']['complete'] and all(v[n] for n in ('same_input','same_ca3','same_ca3_history','same_presented_inputs','same_ticks'))]
    def limits(vals):
        x=list(vals);return [min(x),max(x)] if x else None
    col={f:limits(v['columns']['fields'][f]['rms'] for _,_,v in valid) for f in ('branch_act','branch_v','vd','vs','spikes')}
    frame={f:limits(v['frames']['fields'][f]['rms'] for _,_,v in valid) for f in ('mesh','spikes','tags')}
    relatives=[];changed_zones=[]
    for q,k,v in valid:
        a=q['arms']['matched_matched_source'];b=q['arms']['matched_'+k]
        aa={(z['tick'],z['zone']):z for z in a['columns']};bb={(z['tick'],z['zone']):z for z in b['columns']}
        zones=sorted({key[1] for key in aa.keys()&bb.keys() if aa[key]['branch_v']['sha']!=bb[key]['branch_v']['sha']})
        changed_zones.append(zones)
        n=sum(math.prod(z['branch_v']['shape']) for z in aa.values())
        norm=(sum(z['branch_v']['l2']**2 for z in aa.values())/n)**.5 if n else 0.
        if norm>0:relatives.append(v['columns']['fields']['branch_v']['rms']/norm)
    source_qual=[x for a in r['rows'] for x in a.get('qualification',())]
    return dict(**r['summary'],source_qualification_base=r['source_qualification_base'],
                matched_same_basal_bytes=sum(v['dose_parity']['same_base'] for _,_,v in valid),
                matched_same_active_zone_panels=sum(v['same_active_zones'] for _,_,v in valid),
                first_branch_change_at_first_geometry_change=sum(bool(v['columns']['fields']['branch_v']['first'] and
                    v['geometry_change']['first'] and v['columns']['fields']['branch_v']['first'][0]==v['geometry_change']['first'][1]) for _,_,v in valid),
                branch_changed_zones=changed_zones,branch_v_relative_rms=limits(relatives),
                column_rms_min_max=col,frame_rms_min_max=frame,
                actual_dose_total_abs_difference_max=max((abs(v['dose_parity']['actual_total_a']-v['dose_parity']['actual_total_b']) for _,_,v in valid),default=None),
                g05_payload_bytes=sum(c['payload_bytes_read'] for x in source_qual for c in x['read_counts']),
                g05_interaction_blocks=sum(c['interaction_blocks_read'] for x in source_qual for c in x['read_counts']),
                native_read_elapsed_ms_median={k:median(q['arms'][k]['elapsed_ns'] for q in p)/1e6 for k in p[0]['arms']} if p else {},
                empty_output_arms=sum(not v['tokens'] for q in p for v in q['arms'].values()),
                observed_stock_outcomes=[dict(name=q['name'],tokens=q['arms']['stock']['tokens'],finish=q['arms']['stock']['finish']) for q in p],
                semantic_qualified=False)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);a=p.parse_args()
    raw=gzip.decompress(a.input.read_bytes()) if a.input.suffix=='.gz' else a.input.read_bytes()
    print(json.dumps(summarize(json.loads(raw)),indent=2,allow_nan=False))
