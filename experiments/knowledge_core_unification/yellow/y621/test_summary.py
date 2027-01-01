import json
from pathlib import Path
def test_actual_current_typed_rescue_summary():
 x=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert x['seed']==28671 and x['tick']==161
 assert x['status']=='fixed_current_panel_completed' and x['physical_ticks']==162 and x['preview_ticks']==13
 assert x['history_exact_updates']==128 and x['actual_prior_selected_raw_parity']==5
 assert x['archive_physical_current_exact'] and x['all_same_run_full_owner_rollback_exact']
 assert not any(x[k] for k in ('archive_prepared_full_owner_equal','archive_shared_full_owner_equal','archive_current_full_owner_equal'))
 a=x['alternate'];assert a['actual_qualified'] and a['actual_commit'] and a['actual_new_coordinates']==4 and a['actual_old_prefix_bitwise']
 assert a['actual_current_branch']==[940849,4194304] and a['actual_old_commit_branch']==[0,1] and a['actual_current_tonic_units']==0
 assert a['same_nominal_Q22_units']==940849 and a['max_error']<1e-4
 assert not x['physical_authority'] and not x['same_delivered_dose_authority'] and not x['complete_route_latency_authority']
