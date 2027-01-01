"""Final focused research checks. Explicit native libs only; no runtime activation."""
from pathlib import Path
import sys
from . import final_smoke as base

EXTRA=(
    'purple_cached_adic_transport_jan01.test_cached_adic',
    'purple_native_adic_plan_jan01.test_native_adic',
    'purple_native_adic_compile_jan01.test_native_compile',
    'purple_native_adic_source_jan01.test_native_source',
    'purple_mixed_adic_transport_jan01.test_mixed',
    'purple_hkb_feature_cell_collision_jan01.test_enrolled_lease',
    'purple_hkb_two_residual_bank_jan01.test_two',
    'purple_hkb_light_generation_ticket_jan01.test_ticket',
    'purple_hkb_issued_source_audit_reuse_jan01.test_audit',
    'purple_hkb_local_pair_issued_fast_jan01.test_authority',
)

def main():
    if len(sys.argv)!=2:raise ValueError('explicit new result JSON required')
    p=Path(sys.argv[1]).resolve()
    if p.exists():raise FileExistsError(p)
    base.SUITES+=EXTRA
    rows=base.run(p)
    failures=[x['suite'] for x in rows if x['status']!='pass' or 'skipped=' in x['log']]
    print('suites',len(rows),'tests',sum(x['tests']for x in rows),'failed/skipped suites',failures,flush=True)
    if failures:raise SystemExit(1)
if __name__=='__main__':main()
