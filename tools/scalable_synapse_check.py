"""Paired CPU control of the dense and banded cooperative pathway over real learning steps."""
from pathlib import Path
import copy
import os
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import scalable_learning as io


def main():
    if os.name=="nt":
        io.verify_job()
    import torch
    from ziwago.config import USSynapseCfg
    from ziwago.core.synapse import GenesisSynapse
    torch.set_num_threads(1)
    g=torch.Generator().manual_seed(42)
    with torch.no_grad():
        for width in (256,1024):
            old=GenesisSynapse(width,width,USSynapseCfg(),seed=42)
            old.externally_clocked=True
            new=copy.deepcopy(old)
            old._cooperative_drive=lambda x:x@old.branch_kernel
            elapsed=[0.,0.]
            x=torch.rand(width,width,generator=g)
            max_error=float((new._cooperative_drive(x)-old._cooperative_drive(x)).abs().max())
            for i in range(12):
                x=torch.rand(1,width,generator=g)
                s=torch.rand(1,width,generator=g).gt(.96).float()
                err=torch.randn(1,width,generator=g)
                for k,syn in enumerate((old,new)):
                    syn.advance_time(1.,x,s)
                    start=time.perf_counter()
                    syn.learn(err,x,s,1.,da_phasic=(-1)**i*.5,ach=.5)
                    elapsed[k]+=time.perf_counter()-start
            err={}
            for key in ("w_slow","w_fast","u_syn","eligibility","tag","spine_health","si_omega"):
                u,v=getattr(old,key),getattr(new,key)
                diff=(u-v).abs()
                err[key]=dict(maximum=float(diff.max()),different=int(diff.count_nonzero()))
            io.voice.record(stage="local_parity",width=width,steps=12,elapsed_sec=elapsed,
                            product_delta=max_error,errors=err)
            for k in err:
                torch.testing.assert_close(getattr(old,k),getattr(new,k),rtol=1e-6,atol=1e-7)


if __name__=="__main__":
    main()
