"""Aggregate R31 exact matched outcomes and gate costs, no held selection."""
import json,statistics
from pathlib import Path
from .benchmark_missing_ambiguity import ARMS,VARIANTS
def main():
 d=Path(__file__).parent;r=json.loads((d/'R31_INDEPENDENT_GATE_RESULTS.json').read_text())
 s={e:[x for p in r['panels']for x in p[e]['records']]for e in ('cross','gated')}
 out=dict(panels=len(r['panels']),matched_records=len(s['cross']),score_gap_checks=sum(x['bound_checks']for q in s.values()for x in q),coefficient_radius_checks=sum(x['actual_model_radius_checks']for q in s.values()for x in q),
          constructive_pairs=sum(x['witness_pairs']for q in s.values()for x in q),micro_exact_checks=sum(x['exact_checks']for x in r['micro']),micro=r['micro'],all={})
 for variant in VARIANTS:
  for cap in (4,8):
   for arm in ARMS:
    q={e:[x for x in z if (x['variant'],x['cap'],x['arm'])==(variant,cap,arm)]for e,z in s.items()}
    keys=('transport_bytes','online_cpu_ms','total_cpu_ms','witness_cpu_ms','witness_pair_evaluations','witness_local_numeric_bytes','witness_hypothetical_packet_bytes','witness_checks')
    o={e:dict(n=len(z),cert=sum(x['certified']for x in z),irreducible=sum(x['irreducible']for x in z),mean={k:statistics.mean(x[k]for x in z)for k in keys},median={k:statistics.median(x[k]for x in z)for k in keys},
              gates={k:sum(x[k]for x in z)for k in ('witness_negative_gates','witness_positive_gates','witness_fallback_gates')})for e,z in q.items()}
    o['paired_witness_faster']=sum(b['witness_cpu_ms']<a['witness_cpu_ms']for a,b in zip(q['cross'],q['gated']))
    o['paired_online_faster']=sum(b['online_cpu_ms']<a['online_cpu_ms']for a,b in zip(q['cross'],q['gated']))
    out['all'][f'{variant}_{cap}_{arm}']=o
 (d/'R31_INDEPENDENT_GATE_SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
