"""Summarize frozen raw native receipts, excluding no-output pseudo-retention."""
import json,gzip,sys
from pathlib import Path
from statistics import median
from .study import N4_SOURCE,SOURCE
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4


def summarize(stock,twin):
    assert stock['source']==twin['source']==SOURCE and twin['stock_pin']==n4.seal(stock)
    results=[r for row in twin['rows']for r in row.get('panels',[])];complete=[r for r in results if r['status']=='complete'];old=[x for r in complete for name in ('old_after_natural_controls','old_after_matched_wrong')for x in r[name]]
    panels=[]
    for r in complete:
        arms=r['arms'];wrong=r['comparisons']['wrong'];lit=r['comparisons']['literal'];full=r['comparisons']['stock_full_page']
        rows=[d for w in arms['stock_full_page']['stock_full_page_windows']for d in w['deliveries']]
        panels.append(dict(prompt=r['prompt'],g05=r['g05']['status'],g16=r['g16']['status'],common_sources=r['g16']['common_sources'],joint_rank=r['g16']['winner_rank'],joint_gap=r['g16']['margin'],complete=r['g16']['complete'],
            same_literal_source=r['same_literal_source'],g16_counts=r['g16']['counts'],stock_full_page_ranks=r['g16']['stock_full_page'],
            matched_wrong=wrong,matched_literal=lit,stock_full_page=full,
            expected=arms['stock']['qualification']['expected'],outputs={k:dict(tokens=v['tokens'],finish=v['finish'],positive=v['qualification']['qualified'],scores=[x['score_sha'] for x in v['scores']],ticks=v['ticks'],elapsed_ns=v['elapsed_ns']) for k,v in arms.items()},
            full_page_actual_deliveries=len(rows),full_page_positive_deliveries=sum(d['dose']>0 for d in rows),full_page_sources=sorted({d['record'] for d in rows}),full_page_kinds=sorted({d['kind']for d in rows}),full_page_dose_sum=arms['stock_full_page']['stock_full_page_dose_sum'],full_page_operator_calls=arms['stock_full_page']['stock_full_page_operator_calls'],
            goa_natural_dose_sum=sum(d['applied']for d in arms['natural_goa']['doses']),goa_operator_calls=arms['natural_goa']['operator_calls'],goa_effective_joins=arms['natural_goa']['effective_joins']))
    return dict(source=SOURCE,n4_protocol=N4_SOURCE,stock_positive=[dict(seed=r['seed'],positive=r['positive'],seen_positive=r['seen_positive'],discriminative_skill_qualified=r['discriminative_probe'])for r in stock['rows']],twin_status=[dict(seed=r['seed'],status=r['status'])for r in twin['rows']],
        stock_ticks=stock['physical_ticks'],twin_ticks=twin['physical_ticks'],total_ticks=stock['physical_ticks']+twin['physical_ticks'],
        all_g05_status=[dict(prompt=x['prompt'],status=x['status'])for r in twin['rows']for x in r.get('g05_all',[])],
        tested_whole_record=len(results),complete_whole_record=len(complete),retained_positive_checks=sum(r['qualification']['qualified']and r['same_prior']for r in old),positive_check_denominator=len(old),unique_retained_positive=len({r['prompt']for r in old if r['qualification']['qualified']and r['same_prior']}),
        discriminative_skill_qualified=False,native_semantic_utility_qualified=False,panels=panels,raw_stock_pin=n4.seal(stock),raw_twin_pin=n4.seal(twin))


if __name__=='__main__':
    p=Path(__file__).parent
    s=json.loads(Path(sys.argv[1]).read_text());t=json.loads(Path(sys.argv[2]).read_text());summary=summarize(s,t)
    (p/'SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for name,row in (('STOCK_RESULTS',s),('TWIN_RESULTS',t)):
        (p/(name+'.json.gz')).write_bytes(gzip.compress(json.dumps(row,separators=(',',':'),allow_nan=False).encode(),mtime=0))
