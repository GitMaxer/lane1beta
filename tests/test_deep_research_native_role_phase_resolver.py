import numpy as np
import torch
from tools.probes.deep_research.native_role_phase_resolver import fit_role_vectors,resolve_role_phase

def test_train_input_unique_relocation_without_target_or_guessing():
    a,b,c=np.eye(64,dtype=np.float32)[:3]
    rows=np.stack([[a,b],[a,c]])
    phase={"center":torch.from_numpy(np.stack([a,(b+c)/2]).astype(np.float64)),"rms":torch.tensor([0.,2**-.5],dtype=torch.float64)}
    slot,keys=fit_role_vectors(rows,phase);assert slot==1
    r,info=resolve_role_phase(np.stack([b,a]),phase,slot,keys)
    assert info["status"]=="unique" and r[1]==-1 and np.any(r[0][1])
    assert resolve_role_phase(np.stack([a,a]),phase,slot,keys)[0] is None
    assert resolve_role_phase(np.stack([b,c]),phase,slot,keys)[0] is None
