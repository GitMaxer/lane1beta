import json
from pathlib import Path
R=Path(__file__).parent
def test_actual_scope():
 d=json.loads((R/'summary.json').read_text());m=d['modes'];assert d['total_committed']==609 and d['total_carrier']==293 and d['total_speculative']==89
 assert m['always_stock']['qualified']==0 and m['always_stock']['committed']==256
 assert m['preview_stock']['qualified']==4 and m['preview_stock']['committed']==23 and m['preview_stock']['speculative']==55
 assert m['preview_active']['qualified']==4 and m['preview_active']['committed']==7 and m['preview_active']['speculative']==17 and m['preview_active']['tonic_units']==5720
 assert m['preview_reverse']['qualified']==0 and m['preview_reverse']['committed']==7 and m['preview_reverse']['speculative']==17 and m['preview_active']['max_field_error']<=1e-4 and m['preview_reverse']['max_field_error']>.5
 assert d['owners'][0]['status']=='FIT_solver_refused'
