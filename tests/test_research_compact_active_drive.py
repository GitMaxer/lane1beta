import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.compact_only_synapse import CompactOnlySynapse
from ziwago.research.compact_active_drive import compact_active_drive
def test_active_exact_with_exception_and_dense_fallback():
    a=GenesisSynapse(128,64,USSynapseCfg(density=.6),seed=7);b=GenesisSynapse(128,64,USSynapseCfg(density=.6),seed=7)
    for s in (a,b):
        s.externally_clocked=True;s.learning_enabled=False
        i,j=s.mask.nonzero()[0];s.u_syn[i,j]=.42
    o=CompactOnlySynapse(b);g=torch.Generator().manual_seed(7)
    for n in (0,1,7,128):
        p=torch.zeros(1,128);p[:,torch.randperm(128,generator=g)[:n]]=1.
        p[:,j]=.8 if n else 0
        ref=a.drive(p);out,used=compact_active_drive(o,p);assert torch.equal(ref.view(torch.int32),out.view(torch.int32))
    o.close()
