"""Summarize prior positive stock, observed twin and literal controls separately."""
from __future__ import annotations

import gzip,json
from pathlib import Path
from statistics import median


def summarize(stock,twin):
    positives=[(o['seed'],r['prompt']) for o in stock['rows'] for r in o['reads'] if r['qualification']['qualified']]
    owners=[o for o in twin['rows'] if o['status']=='complete'];reads=[x for o in owners for x in o['literal_reads'] if x['status']=='complete'];matched=[x for x in reads if x['matched_compare']['qualified']]
    old=[(o['seed'],r['prompt'],r['qualification']['qualified'] and r['same_prior']) for o in owners for x in o['literal_reads'] for k in ('old_after_natural_wrong','old_after_matched_wrong') for r in x.get(k,())]
    unique={p for p in positives if any((o,s)==p for o,s,v in old) and all(v for o,s,v in old if (o,s)==p)}
    comparisons=[];g05=[q for o in owners for q in o['g05_all']];all_g05=g05+[r['g05'] for o in owners for r in o['literal_reads']]
    for r in matched:
        a,b=r['arms']['source'],r['arms']['wrong'];d=r['matched_compare']['dose_parity']
        x={tuple(q['key']):q for q in a['doses'] if q['applied']>0};y={tuple(q['key']):q for q in b['doses'] if q['applied']>0}
        common=x.keys()&y.keys()
        comparisons.append(dict(prompt=r['prompt'],status=r['status'],g05_status=r['g05']['status'],dose=d,
           distinct_role_geometry=sum(x[k]['geometry']!=y[k]['geometry'] for k in common),
           distinct_source_record=sum(x[k]['record']!=y[k]['record'] for k in common),
           exact_score_rows=sum(q==s for q,s in zip(a['scores'],b['scores'])),score_rows=len(a['scores']),
           same_scores=a['scores']==b['scores'],same_outcome=r['matched_compare']['same_outcome'],
           branch_v=r['matched_compare']['columns']['fields']['branch_v'],frames=r['matched_compare']['frames']['fields'],
           source_qualification=a['qualification'],wrong_qualification=b['qualification']))
    stock_reads={o['seed']:{r['prompt']:r for r in o['reads']} for o in stock['rows']}
    twin_exact=0;branch_exact=0;train_exact=0
    for o in owners:
        a=stock_reads[o['seed']]
        twin_exact+=sum(r['same_stock'] for r in o['reads'])
        branch_exact+=sum(all(r[k]==a[r['prompt']][k] for k in ('columns','frames','ca3_history','queries','scores')) for r in o['reads'])
        b=next(q for q in stock['rows'] if q['seed']==o['seed'])
        train_exact+=sum(x['signature']==y['signature'] for x,y in zip(o['training'],b['training'],strict=True))
    return dict(source=stock['source'],stock_owners=len(stock['rows']),stock_probes=sum(len(o['reads']) for o in stock['rows']),
                current_historical_output_parity=sum(r['historical_exact'] for o in stock['rows'] for r in o['reads']),
                current_historical_initial_weight_parity=sum(o['historical_initial_weight_exact'] for o in stock['rows']),
                stock_positives=len(positives),stock_seen_positives=sum(len(o['seen_positive']) for o in stock['rows']),
                eligible_stock_owners=sum(bool(o['seen_positive']) for o in stock['rows']),
                discriminative_stock_owners=sum(o['discriminative_probe'] for o in stock['rows']),
                eligible_twin_owners=len(owners),twin_training_exact=train_exact,twin_stock_exact=twin_exact,twin_full_measured_branch_score_exact=branch_exact,
                observe_training_zero_dose_rows=sum(r['observe_zero_rows'] for o in owners for r in o['training']),
                actual_pages=sum(len(o['pages']) for o in owners),g05_independent_queries=len(g05),
                g05_candidate_only=sum(q['status']=='candidate_only' for q in g05),g05_ambiguous=sum(q['status']=='ambiguous_role_candidate' for q in g05),
                g05_role_field_reads=sum(c['roles_read'] for q in all_g05 for c in q['counts']),
                g05_payload_bytes=sum(c['payload_bytes_read'] for q in all_g05 for c in q['counts']),
                g05_reader_page_authority_calls=sum(c['page_authority_reads'] for q in all_g05 for c in q['counts']),
                g05_extra_qualification_calls=sum(q['qualification_calls'] for q in all_g05),
                literal_seen_reads=len(reads),literal_equal_dose=len(matched),positive_dose_slots=sum(x['dose']['common'] for x in comparisons),
                exact_basal_slots=sum(x['dose']['same_base'] for x in comparisons),
                distinct_role_geometry=sum(x['distinct_role_geometry'] for x in comparisons),distinct_source_record=sum(x['distinct_source_record'] for x in comparisons),
                exact_paired_full_score_rows=sum(x['exact_score_rows'] for x in comparisons),total_paired_full_score_rows=sum(x['score_rows'] for x in comparisons),
                branch_v_changed=sum(x['branch_v']['changed']>0 for x in comparisons),changed_responses=sum(not x['same_outcome'] for x in comparisons),
                retained_positive_responses_unique=len(unique),retained_positive_repeated=sum(v for _,_,v in old),old_positive_repeated_total=len(old),
                stock_ticks=stock['physical_ticks'],twin_ticks=twin['physical_ticks'],total_physical_ticks=stock['physical_ticks']+twin['physical_ticks'],
                comparisons=comparisons,literal_native_read_median_ms={k:median(r['arms'][k]['elapsed_ns'] for r in reads)/1e6 for k in reads[0]['arms']} if reads else {},
                semantic_qualified=False,g05_native_utility_qualified=False)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stock',type=Path);p.add_argument('twin',type=Path);a=p.parse_args()
    def read(path):return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes())
    print(json.dumps(summarize(read(a.stock),read(a.twin)),indent=2,allow_nan=False))
