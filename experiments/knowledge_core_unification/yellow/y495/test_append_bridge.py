import numpy as np
from .append_bridge import AppendBridge,Factor,blob

def test_rank_one_formula_exact_old_tangent_and_new_target():
 x=np.eye(256)[:3];q=np.eye(64)[:3];f=Factor(blob(x[0]),blob(q[0]));old=AppendBridge('x','g','c',(),(f,),(),'');newfield=x[0]+x[1]+x[2];protected=np.stack([x[0],x[1]]);r=newfield-protected.T@(protected@newfield);u=r/(r@newfield);delta=q[1]-old.apply(newfield);new=AppendBridge('x','g2','c2',(),(f,Factor(blob(u),blob(delta))),(),'');assert np.array_equal(old.apply(x[0]),new.apply(x[0])) and np.array_equal(old.apply(x[1]),new.apply(x[1])) and np.array_equal(new.apply(newfield),q[1]) and new.factors[0]==f

def test_verified_actual_append_and_historical_numeric_preservation():
 import json
 from pathlib import Path
 x=json.loads(Path(__file__).with_name('actual.json').read_text());g=[r for p in x['genuine'] for r in p['rows']];a=[r for p in x['archived'] for r in p['rows']];assert len(g)==9 and len(a)==10 and all(r['old_factor_bytes_exact'] for r in g+a)
 assert max(r['old_output_max_drift'] for r in g+a)<1e-12 and max(r['current_factual_max_error'] for r in g+a)<1e-6
 assert max(r['refit_old_measured_drift'] for r in a)>1e-7 and max(r['protected_append_drift'] for r in a)<1e-12

def test_five_factual_bridge_guards():
 import json
 from pathlib import Path
 a=json.loads(Path(__file__).with_name('guard.json').read_text());assert len(a)==5 and all(r['refused'] for r in a)
 assert any(r['name']=='dependent_protected_new_direction' for r in a) and any(r['name']=='same_namespace_different_live_owner' for r in a)
