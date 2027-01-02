"""Summarize locked R29 benchmark, no selection on held."""
import json,statistics
from pathlib import Path
from .benchmark_missing_ambiguity import ARMS,VARIANTS

def summary(raw):
    rows=[r for p in raw['panels']for r in p['records']];out={}
    for variant in VARIANTS:
        for cap in (4,8):
            k=f'{variant}_{cap}';out[k]={}
            for arm in ARMS:
                q=[r for r in rows if (r['variant'],r['cap'],r['arm'])==(variant,cap,arm)]
                if not q:continue
                means={x:statistics.mean(r[x]for r in q)for x in ('transport_bytes','cell_bits','model_read_bytes','model_command_bytes','source_round_bytes','online_cpu_ms','total_cpu_ms','witness_cpu_ms','witness_hypothetical_packet_bytes','witness_local_numeric_bytes','direct_numeric_cpu_ms','direct_robust_oracle_cpu_ms','witness_checks')}
                out[k][arm]=dict(n=len(q),certified=sum(r['certified']for r in q),robust_oracle=sum(r['robust_oracle_winner'] is not None for r in q),irreducible=sum(r['irreducible']for r in q),reference_correct_pair=sum(r['reference_correct_pair']for r in q),witness_pairs=sum(r['witness_pairs']for r in q),minimum_certified_witness_gap=min((r['witness_minimum_certified_gap']for r in q if r['irreducible']),default=None),minimum_constructive_gap=min((r['witness_minimum_constructive_gap']for r in q if r['irreducible']),default=None),means=means)
    return dict(panels=len(raw['panels']),records=len(rows),whole_unavailable_controls=sum(len(p['whole_unavailable_controls'])for p in raw['panels']),score_gap_checks=sum(r['bound_checks']for r in rows),model_radius_checks=sum(r['actual_model_radius_checks']for r in rows),certified_witness_pairs=sum(r['witness_pairs']for r in rows),all=out)

if __name__=='__main__':
    d=Path(__file__).parent
    o=summary(json.loads((d/'R29_IRREDUCIBLE_MISSING_RESULTS.json').read_text()))
    (d/'R29_IRREDUCIBLE_MISSING_SUMMARY.json').write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
