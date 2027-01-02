"""Aggregate R34 exact legal noncorner fallback, no held selection."""
import json,statistics
from pathlib import Path
from .benchmark_missing_ambiguity import ARMS,VARIANTS
def main():
 d=Path(__file__).parent;r=json.loads((d/'R34_CONVEX_HYPOTHETICAL_RESULTS.json').read_text())
 s={e:[x for p in r['panels']for x in p[e]['records']]for e in ('gated_exclusion','gated_interior')}
 out=dict(panels=len(r['panels']),matched_records=len(s['gated_exclusion']),score_gap_checks=sum(x['bound_checks']for q in s.values()for x in q),coefficient_radius_checks=sum(x['actual_model_radius_checks']for q in s.values()for x in q),
          constructive_pairs=sum(x['witness_pairs']for q in s.values()for x in q),earlier_proofs=sum(b['irreducible']and len(b['actions'])<len(a['actions'])for a,b in zip(s['gated_exclusion'],s['gated_interior'])),
          new_proofs=sum(b['irreducible']and not a['irreducible']for a,b in zip(s['gated_exclusion'],s['gated_interior'])),synthetic=r['synthetic'],all={})
 for variant in VARIANTS:
  for cap in (4,8):
   for arm in ARMS:
    q={e:[x for x in z if (x['variant'],x['cap'],x['arm'])==(variant,cap,arm)]for e,z in s.items()}
    keys=('transport_bytes','online_cpu_ms','total_cpu_ms','witness_cpu_ms','witness_geometry_setup_cpu_ms','witness_pair_evaluations','witness_local_numeric_bytes','witness_hypothetical_packet_bytes','witness_checks','witness_center_evaluations','witness_excluded_rows','witness_context_bytes','witness_context_cpu_ms','witness_interior_cpu_ms','witness_interior_logical_bytes')
    counts=('witness_interior_attempts','witness_interior_checks','witness_interior_proofs','witness_interior_improved_facets')
    o={e:dict(n=len(z),cert=sum(x['certified']for x in z),irreducible=sum(x['irreducible']for x in z),mean={k:statistics.mean(x[k]for x in z)for k in keys},counts={k:sum(x[k]for x in z)for k in counts})for e,z in q.items()}
    o['earlier_proofs']=sum(b['irreducible']and len(b['actions'])<len(a['actions'])for a,b in zip(q['gated_exclusion'],q['gated_interior']))
    o['new_proofs']=sum(b['irreducible']and not a['irreducible']for a,b in zip(q['gated_exclusion'],q['gated_interior']))
    out['all'][f'{variant}_{cap}_{arm}']=o
 (d/'R34_CONVEX_HYPOTHETICAL_SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
