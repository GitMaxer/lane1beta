import numpy as np
import torch
from tools.probes.native_source_availability_cue_v673 import inventory,NEW_TRAIN
from tools.probes.deep_research.native_role_source_support import RoleSource,RoleSourceInventory
from tools.probes.deep_research.native_contextual_role import _fingerprints
from tools.probes.deep_research.native_evidence_phase import inject_evidence


def test_source_membership_is_input_only_and_no_unresolved_promotion():
    v=np.eye(64)[:3];r=RoleSource('input-a',_fingerprints(v)[1],'a'*64);i=RoleSourceInventory.from_rows([r])
    assert i.observe_role(v,1,local_status='unique')['status']=='supported'
    assert i.observe_role(v,2,local_status='unique')['status']=='unobserved'
    assert i.observe_role(v,None,local_status='shadow_veto')['status']=='unresolved_role'
    phase={'center':torch.zeros(3,64,dtype=torch.float64),'rms':torch.tensor([0.,1.,0.],dtype=torch.float64)}
    x=np.zeros((3,64));x[1]=v[1];y,shift=inject_evidence(x,0,phase,1,admitted=True)
    assert np.array_equal(x[1],y[1]) and not np.array_equal(x[0],y[0]) and np.array_equal(x[2],y[2])
    z,_=inject_evidence(x,0,phase,1,admitted=False);assert z is x


def test_same_teacher_inventory_and_disjoint_held():
    facts,alt,cases,lessons=inventory()
    assert len(lessons['contrast'])==8 and len(cases['T'])==4 and len(cases['U'])+len(cases['V'])==8
    assert len(NEW_TRAIN)==4 and not {p for seq in lessons.values() for p,_ in seq}&{c.prompt for g in ('R','U','S','V') for c in cases[g]}
