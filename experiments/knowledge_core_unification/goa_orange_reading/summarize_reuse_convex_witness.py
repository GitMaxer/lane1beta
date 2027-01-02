"""Aggregate R35 exact matched fallback reuse costs."""
import json,statistics
from pathlib import Path
from .benchmark_missing_ambiguity import ARMS,VARIANTS
def main():
 d=Path(__file__).parent;r=json.loads((d/'R35_CALL_LOCAL_FALLBACK_REUSE_RESULTS.json').read_text())
 s={e:[x for p in r['panels']for x in p[e]['records']]for e in ('gated_interior','gated_interior_reuse')}
 out=dict(panels=len(r['panels']),matched_records=len(s['gated_interior']),score_gap_checks=sum(x['bound_checks']for q in s.values()for x in q),coefficient_radius_checks=sum(x['actual_model_radius_checks']for q in s.values()for x in q),
          constructive_pairs=sum(x['witness_pairs']for q in s.values()for x in q),reused_center_rows=sum(x['witness_reused_center_rows']for x in s['gated_interior_reuse']),recomputed_center_rows=sum(x['witness_recomputed_center_rows']for x in s['gated_interior_reuse']),synthetic=r['synthetic'],all={})
 for variant in VARIANTS:
  for cap in (4,8):
   for arm in ARMS:
    q={e:[x for x in z if (x['variant'],x['cap'],x['arm'])==(variant,cap,arm)]for e,z in s.items()}
    keys=('transport_bytes','online_cpu_ms','total_cpu_ms','witness_cpu_ms','witness_geometry_setup_cpu_ms','witness_pair_evaluations','witness_local_numeric_bytes','witness_hypothetical_packet_bytes','witness_checks','witness_center_evaluations','witness_context_bytes','witness_context_cpu_ms','witness_interior_cpu_ms','witness_interior_logical_bytes','witness_reused_center_rows','witness_recomputed_center_rows','witness_reuse_retained_bytes','witness_reuse_integrity_bytes','witness_reuse_retention_cpu_ms')
    o={e:dict(n=len(z),cert=sum(x['certified']for x in z),irreducible=sum(x['irreducible']for x in z),mean={k:statistics.mean(x[k]for x in z)for k in keys})for e,z in q.items()}
    o['paired_witness_faster']=sum(b['witness_cpu_ms']<a['witness_cpu_ms']for a,b in zip(q['gated_interior'],q['gated_interior_reuse']))
    out['all'][f'{variant}_{cap}_{arm}']=o
 (d/'R35_CALL_LOCAL_FALLBACK_REUSE_SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
