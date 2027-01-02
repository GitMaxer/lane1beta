"""Summarize N3 measured comparator operands and matched physical outcomes.

All robust-crossing and affected-gap classifications are postprocessing of
captured actual native values. No fitting or action on held data.
"""
from __future__ import annotations

import gzip,json
from pathlib import Path
from statistics import median

import numpy as np

from .threshold import SOURCE,FRACTIONS,BASE_WARM,compare_margin,choose_policy
from experiments.knowledge_core_unification.goa_orange_native_counterfactual import counterfactual as n2


def unpack(arm):
    out=[]
    for r in arm['pyr']:
        row={k:r[k] for k in ('tick','zone','comparator_valid')}
        for k in ('pre_reset','theta','margin','eligible','refractory','down','spikes'):
            row[k]=np.asarray(r[k]['values'],dtype=bool if k in ('eligible','down') else float)
        out.append(row)
    return out


def affected(a,b,source_zone):
    aa={(r['tick'],r['zone']):r for r in a};bb={(r['tick'],r['zone']):r for r in b};gaps=[];ratios=[];deltas=[];near=[];zones=set();cells=0
    for k in aa.keys()&bb.keys():
        x,y=aa[k],bb[k]
        if not x['comparator_valid'] or not y['comparator_valid']:continue
        mask=x['eligible']&y['eligible'];delta=y['margin']-x['margin'];changed=mask&(delta!=0)
        if np.any(changed):zones.add(k[1])
        if k[1]!=source_zone:continue
        cells+=int(mask.sum());near.extend(abs(x['margin'][mask]).tolist())
        gap=abs(x['margin'][changed]);d=abs(delta[changed]);gaps.extend(gap.tolist());deltas.extend(d.tolist());ratios.extend((d/np.maximum(gap,1e-12)).tolist())
    return dict(source_zone=source_zone,source_zone_eligible_cells=cells,
                source_zone_min_gap=min(near) if near else None,affected_eligible_cells=len(gaps),
                affected_min_gap=min(gaps) if gaps else None,affected_max_delta=max(deltas) if deltas else None,
                affected_max_delta_over_gap=max(ratios) if ratios else None,changed_zones=sorted(zones))


def shared_stock_flips(stock,a,b):
    """Spike identity classification only, not success/semantic rubric."""
    xx={(r['tick'],r['zone']):r for r in stock};aa={(r['tick'],r['zone']):r for r in a};bb={(r['tick'],r['zone']):r for r in b}
    common=sorted(xx.keys()&aa.keys()&bb.keys());f0=f1=both=distinct=0
    for k in common:
        x,y,z=xx[k]['spikes']!=0,aa[k]['spikes']!=0,bb[k]['spikes']!=0
        f0+=int(np.sum(x!=y));f1+=int(np.sum(x!=z));both+=int(np.sum((x!=y)&(x!=z)));distinct+=int(np.sum(y!=z))
    return dict(common_rows=len(common),same_keys=xx.keys()==aa.keys()==bb.keys(),source_vs_stock_flips=f0,wrong_vs_stock_flips=f1,
                generic_shared_stock_flips=both,source_vs_wrong_flips=distinct)


def crossing_audit(stock,a,b,natural_source,natural_wrong):
    """Separate the first actual spike divergence from later recurrence.

    This is measured operand evidence, not a proof of semantic correctness.
    Raw somatic voltage after a reset can make later aggregate RMS enormous.
    """
    xx={(r['tick'],r['zone']):r for r in unpack(stock)};aa={(r['tick'],r['zone']):r for r in unpack(a)};bb={(r['tick'],r['zone']):r for r in unpack(b)}
    nn=[{(r['tick'],r['zone']):r for r in unpack(x)} for x in (natural_source,natural_wrong)]
    out=[];first=None
    for k in sorted(aa.keys()&bb.keys()):
        x,y=aa[k],bb[k]
        for idx in np.argwhere(x['spikes']!=y['spikes']):
            i=tuple(map(int,idx));first=k if first is None else first;st=xx.get(k)
            out.append(dict(tick=k[0],zone=k[1],cell=list(i),is_first_tick=k==first,
                            source_spike=float(x['spikes'][i]),wrong_spike=float(y['spikes'][i]),
                            stock_spike=None if st is None else float(st['spikes'][i]),
                            source_margin=float(x['margin'][i]),wrong_margin=float(y['margin'][i]),
                            stock_margin=None if st is None else float(st['margin'][i]),
                            source_theta=float(x['theta'][i]),wrong_theta=float(y['theta'][i]),
                            both_eligible=bool(x['eligible'][i] and y['eligible'][i]),
                            natural_margins=[float(q[k]['margin'][i]) if k in q else None for q in nn]))
    if first is None:return None
    da={tuple(d['key']):d for d in a['doses'] if d['key'][1]<=first[0]};db={tuple(d['key']):d for d in b['doses'] if d['key'][1]<=first[0]}
    common=da.keys()&db.keys()
    prefix=compare_margin([r for k,r in aa.items() if k[0]<=first[0]],[r for k,r in bb.items() if k[0]<=first[0]])
    return dict(first_causal_prefix=prefix,pre_first_basal_common=len(common),pre_first_basal_exact=sum(da[k]['base']==db[k]['base'] for k in common),
                pre_first_same_slots=da.keys()==db.keys(),crossings=out)


def first_window(a,b,targets):
    """Strict first-presented-input prefix secondary if later generation diverged."""
    if not a['physical'] or not b['physical'] or a['input_sha']!=b['input_sha'] or a['ca3_sha']!=b['ca3_sha']:return None
    x,y=a['physical'][0],b['physical'][0]
    if any(x[k]!=y[k] for k in ('position','tick_start','tick_end','presented')):return None
    start,end=x['tick_start'],x['tick_end']
    selected={tuple(q['slot']):q['dose'] for q in targets if start<q['slot'][1]<=end}
    d=n2.dose_parity([q for q in a['doses'] if start<q['key'][1]<=end],[q for q in b['doses'] if start<q['key'][1]<=end],selected)
    if not d['complete']:return None
    stats=compare_margin([q for q in unpack(a) if start<q['tick']<=end],[q for q in unpack(b) if start<q['tick']<=end])
    if stats['invalid_rows']:return None
    return dict(dose=d,threshold=stats,start=start,end=end)


def lohi(vals):
    x=[v for v in vals if v is not None];return [min(x),max(x)] if x else None


def summarize(cal,held):
    if held['source']!=SOURCE or held['policy']!=cal['policy'] or choose_policy(cal['rows'])!=cal['policy']:raise ValueError('calibration/source mismatch')
    panels=[(o,p) for o in held['rows'] for p in o.get('panels',()) if p['status']=='complete'];records=[];prefix=[]
    for owner,p in panels:
        stock=p['arms']['stock'];sp=unpack(stock)
        for row in p['records']:
            if 'compare' not in row:
                records.append(dict(seed=owner['seed'],warm=p['warm_ticks'],fraction=row['fraction'],status=row['status']));continue
            frac=row['fraction'];rec=row['compare'];label=f'{frac:.2f}';a=p['arms']['source_'+label];b=p['arms']['wrong_'+label]
            aa,bb=unpack(a),unpack(b);zone=a['receipt']['role_pins'][0]['zone']
            info=dict(seed=owner['seed'],warm=p['warm_ticks'],fraction=frac,status=row['status'],
                      dose=rec['dose_parity'],threshold=rec['threshold'],affected=affected(aa,bb,zone),
                      geometry_change=rec['geometry_change'],stock_spike_classification=shared_stock_flips(sp,aa,bb),
                      stock_same_input_sequence=all(stock[k]==x[k] for x in (a,b) for k in ('input_sha','ca3_sha','ca3_history','ticks'))
                          and all([q['presented'] for q in stock['physical']]==[q['presented'] for q in x['physical']] for x in (a,b)),
                      stages=dict(columns=rec['columns']['fields'],pyr=rec['pyr']['fields'],frames=rec['frames']['fields']),
                      source_vs_stock_threshold=row['versus_stock']['threshold'],wrong_vs_stock_threshold=compare_margin(sp,bb),
                      same_outcome=rec['same_outcome'],same_active_zones=rec['same_active_zones'],
                      crossing_audit=crossing_audit(stock,a,b,p['arms']['natural_source'],p['arms']['natural_wrong']) if rec['threshold']['spike_flips_all'] else None,
                      present_same=rec['same_presented_inputs'])
            records.append(info)
            if row['status']!='matched':
                first=first_window(a,b,row['targets'])
                if first:prefix.append(dict(seed=owner['seed'],warm=p['warm_ticks'],fraction=frac,**first))
    valid=[r for r in records if r['status']=='matched'];by_frac={}
    for f in FRACTIONS:
        x=[r for r in valid if r['fraction']==f];t=[r['threshold'] for r in x]
        by_frac[str(f)]=dict(attempted=sum(r['fraction']==f for r in records),qualified=len(x),
                            positive_slots=sum(r['dose']['common'] for r in x),bitwise_same_basal=sum(r['dose']['same_base'] for r in x),
                            branch_v_changed=sum(r['stages']['columns']['branch_v']['changed']>0 for r in x),
                            basal_conductance_changed=sum(r['stages']['pyr']['g_ampa']['changed']>0 for r in x),
                            soma_margin_changed=sum(r['stages']['pyr']['margin']['changed']>0 for r in x),
                            eligible_margin_rms=lohi(r['eligible_margin_rms'] for r in t),eligible_margin_max=lohi(r['eligible_margin_max'] for r in t),
                            no_spike_change_median_margin_rms=float(median([r['eligible_margin_rms'] for r in t if not r['spike_flips_all']])) if any(not r['spike_flips_all'] for r in t) else None,
                            no_spike_change_max_mesh_rms=max((r['stages']['frames']['mesh']['rms'] for r in x if not r['threshold']['spike_flips_all']),default=None),
                            affected_min_gap=lohi(r['affected']['affected_min_gap'] for r in x),
                            affected_max_delta_over_gap=lohi(r['affected']['affected_max_delta_over_gap'] for r in x),
                            comparator_sign_crossings=sum(r['sign_crossings_common_eligible'] for r in t),
                            actual_spike_flips=sum(r['spike_flips_all'] for r in t),
                            robust_crossings=sum(r['robust_margin_crossings'] for r in t),
                            stock_input_qualified_pairs=sum(r['stock_same_input_sequence'] for r in x),
                            generic_shared_stock_flips=sum(r['stock_spike_classification']['generic_shared_stock_flips'] for r in x if r['stock_same_input_sequence']),
                            mesh_changed=sum(r['stages']['frames']['mesh']['changed']>0 for r in x),
                            changed_responses=sum(not r['same_outcome'] for r in x))
    return dict(source=SOURCE,policy=cal['policy'],calibration_owners=len(cal['rows']),calibration_ticks=cal['physical_ticks'],
                calibration_acquired_pages=sum(x['status']=='acquired' for o in cal['rows'] for x in o['lessons']),
                held_owners=len(held['rows']),held_comparable_owners=sum(any(p['status']=='complete' for p in o.get('panels',())) for o in held['rows']),
                held_acquired_pages=sum(x['status']=='acquired' for o in held['rows'] for x in o['lessons']),
                held_panels=len(panels),held_ticks=held['physical_ticks'],total_physical_ticks=held['physical_ticks']+cal['physical_ticks'],
                g05_qualified=len(panels),g05_role_reads=sum(c['roles_read'] for _,p in panels for c in p['qualification']['counts']),
                g05_payload_bytes=sum(c['payload_bytes_read'] for _,p in panels for c in p['qualification']['counts']),
                g05_reader_page_authority_calls=sum(c['page_authority_reads'] for _,p in panels for c in p['qualification']['counts']),
                g05_extra_qualification_calls=sum(p['qualification']['qualification_calls'] for _,p in panels),
                dose_comparisons=len(records),qualified=len(valid),first_window_only_qualified=len(prefix),
                stock_observe_exact=sum(p['stock_observe_exact'] for _,p in panels),
                old_positive_count=sum(p['old_positive'] for _,p in panels),old_positive_retained=sum(p['old_positive_retained'] for _,p in panels),
                old_stock_rollback_exact=sum(p['old_stock_parity'] for _,p in panels),
                bank_gain=lohi(p['bank_gain'] for _,p in panels),
                stock_min_eligible_margin=lohi(p['stock_margin']['min_abs_margin'] for _,p in panels),
                native_read_median_ms={k:median(p['arms'][k]['elapsed_ns'] for _,p in panels if k in p['arms'])/1e6 for k in panels[0][1]['arms']} if panels else {},
                no_mesh_event_arms=sum(a['finish']=='no_mesh_event' for _,p in panels for a in p['arms'].values()),
                empty_output_arms=sum(not a['tokens'] for _,p in panels for a in p['arms'].values()),
                read_arms=sum(len(p['arms']) for _,p in panels),by_fraction=by_frac,comparisons=records,prefix_secondary=prefix,
                semantic_qualified=False)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('calibration',type=Path);p.add_argument('held',type=Path);a=p.parse_args()
    def read(path):return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes())
    print(json.dumps(summarize(read(a.calibration),read(a.held)),indent=2,allow_nan=False))
