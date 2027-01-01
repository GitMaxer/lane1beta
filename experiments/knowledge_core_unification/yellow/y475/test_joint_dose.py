import numpy as np,pytest
from .joint_dose import joint_slot,verify_base,mass,ABS

def test_exact_intersection_shift_preserves_support_and_total():
 a=np.array([np.nextafter(np.float32(.5),np.float32(0)),0],dtype='f4');q=np.array([.125,0],dtype='f4');out,m=joint_slot((a,a),(q,q));assert out is not None and m['reason']=='nearest_common_mass' and mass(out[0])==mass(out[1]) and mass(out[0])!=mass(q)
 assert np.array_equal(out[0]>0,q>0) and abs(float(out[0][0]-q[0]))<=ABS and verify_base(a,out[0],m,0)
 with pytest.raises(ValueError):verify_base(a+np.float32(1e-6),out[0],m,0)

def test_real_parity_no_common_mass_refuses():
 a=np.array([np.nextafter(np.float32(.5),np.float32(0))],dtype='f4');b=np.array([.5],dtype='f4');q=np.array([.125],dtype='f4');out,m=joint_slot((a,b),(q,q));assert out is None and m['reason']=='no_common_mass_within_envelope'

def test_exact_original_and_two_slot_compensation():
 a=np.array([.5,.25],dtype='f4');q=np.array([.125,.0625],dtype='f4');o,m=joint_slot((a,a),(q,q[::-1].copy()));assert m['reason']=='planned_mass_exact' and mass(o[0])==mass(q) and mass(o[1])==mass(q)
 with pytest.raises(AssertionError):joint_slot((a,a),(q,q/2))

def test_tiny_positive_coordinate_refused_no_fabrication():
 a=np.array([2.],dtype='f4');q=np.array([1e-11],dtype='f4');o,m=joint_slot((a,a),(q,q));assert o is None

def test_frozen_actual_anchor_plan_summary():
 import json
 from pathlib import Path
 x=json.loads(Path(__file__).with_name('actual.json').read_text())['summary'];assert x==dict(cases=12,old_all=8,joint_all=12,slots=58,old_slots=54,joint_slots=58,shifted=4,newly_supported_slots=4)
