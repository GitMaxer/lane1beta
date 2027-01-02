"""Aggregate R32 exact matched setup/overall costs, no held selection."""
import json,statistics
from pathlib import Path
from .benchmark_missing_ambiguity import ARMS,VARIANTS
def main():
 d=Path(__file__).parent;r=json.loads((d/'R32_REVIEWED_VERTEX_RESULTS.json').read_text())
 s={e:[x for p in r['panels']for x in p[e]['records']]for e in ('gated','gated_reuse')}
 out=dict(panels=len(r['panels']),matched_records=len(s['gated']),score_gap_checks=sum(x['bound_checks']for q in s.values()for x in q),coefficient_radius_checks=sum(x['actual_model_radius_checks']for q in s.values()for x in q),
          constructive_pairs=sum(x['witness_pairs']for q in s.values()for x in q),micro_vertex_checks=sum(x['vertex_checks']for x in r['micro']),micro_center_score_checks=sum(x['center_score_checks']for x in r['micro']),micro=r['micro'],all={})
 for variant in VARIANTS:
  for cap in (4,8):
   for arm in ARMS:
    q={e:[x for x in z if (x['variant'],x['cap'],x['arm'])==(variant,cap,arm)]for e,z in s.items()}
    keys=('transport_bytes','online_cpu_ms','total_cpu_ms','witness_cpu_ms','witness_geometry_setup_cpu_ms','witness_geometry_review_bytes','witness_geometry_array_bytes','witness_pair_evaluations','witness_local_numeric_bytes','witness_hypothetical_packet_bytes','witness_checks')
    o={e:dict(n=len(z),cert=sum(x['certified']for x in z),irreducible=sum(x['irreducible']for x in z),mean={k:statistics.mean(x[k]for x in z)for k in keys},median={k:statistics.median(x[k]for x in z)for k in keys})for e,z in q.items()}
    o['paired_setup_faster']=sum(b['witness_geometry_setup_cpu_ms']<a['witness_geometry_setup_cpu_ms']for a,b in zip(q['gated'],q['gated_reuse']))
    o['paired_witness_faster']=sum(b['witness_cpu_ms']<a['witness_cpu_ms']for a,b in zip(q['gated'],q['gated_reuse']))
    o['paired_online_faster']=sum(b['online_cpu_ms']<a['online_cpu_ms']for a,b in zip(q['gated'],q['gated_reuse']))
    out['all'][f'{variant}_{cap}_{arm}']=o
 (d/'R32_REVIEWED_VERTEX_SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
