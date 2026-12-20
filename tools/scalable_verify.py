"""Independent CPU reconstruction of the complete fitted decoder from raw statistics."""
from pathlib import Path
import argparse
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scalable_learning as io


def main():
    if os.name=="nt":
        io.verify_job()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fit",type=Path)
    cli.add_argument("--compare",type=Path,nargs="+",default=[])
    a=cli.parse_args()
    import torch
    from scalable_assess import compare
    from scalable_reduce import unpack
    torch.set_num_threads(1)
    model=io.load(a.fit)
    if "retention" in model:
        raise ValueError("This reference only accepts unconstrained projections")
    w=unpack(model,"cpu")
    gram=model["gram"]
    cross=torch.zeros(w.shape,dtype=gram.dtype)
    cross[:,model["active"]]=model["cross"]
    mean=cross.mean(dim=1,keepdim=True)
    # Independent LU solve and expansion over the entire vocabulary.
    lu,pivots=torch.linalg.lu_factor(gram+model["ridge"]*torch.eye(len(gram),dtype=gram.dtype))
    worst=0.
    for i in range(0,w.shape[1],1024):
        expected=torch.linalg.lu_solve(lu,pivots,cross[:,i:i+1024]-mean)
        actual=w[:,i:i+1024]
        worst=max(worst,float((expected-actual).abs().max()))
        torch.testing.assert_close(actual,expected.float(),atol=1e-6,rtol=1e-5)
    io.voice.record(stage="full_verify",vocabulary=w.shape[1],positions=int(model["counts"].sum()),
                    max_abs_vs_float64=worst)
    for path in a.compare:
        other=io.load(path)
        deltas=compare(model,other)
        torch.testing.assert_close(w,unpack(other,"cpu"),atol=2e-6,rtol=2e-5)
        io.voice.record(stage="compare",model=path.name,max_abs=deltas)


if __name__=="__main__":
    main()
