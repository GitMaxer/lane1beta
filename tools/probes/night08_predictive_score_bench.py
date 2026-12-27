"""CPU-only controlled score admission overhead, not a G3 benchmark."""
import json
import statistics
import subprocess
import time

import torch

from ziwago.cognition.language.predictive_readout import PredictiveCodingCorticalReadout

BASELINE = 'b8313049d89285f1c2289bab0896d6671bea8397'


def main():
    namespace={}
    # Load exact historical source from the local research branch history.
    old_source=subprocess.check_output(['git','show',BASELINE+':ziwago/cognition/language/predictive_readout.py']).decode()
    exec(compile(old_source,'<baseline-predictive-readout>','exec'),namespace)
    old=namespace['PredictiveCodingCorticalReadout'](seed=7)
    new=PredictiveCodingCorticalReadout(seed=7)
    g=torch.Generator().manual_seed(7)
    a=torch.randn(64,generator=g); b=torch.randn(64,generator=g)
    ids=torch.randperm(50257,generator=g)[:48].tolist(); args=(0,1,2,a,b,ids)
    assert old.score_candidates(*args)==new.score_candidates(*args)
    for m in (old,new):
        for _ in range(40):
            m.score_candidates(*args)
    times=[[],[]]
    for r in range(8):
        for idx,m in enumerate((old,new) if r%2==0 else (new,old)):
            start=time.perf_counter()
            for _ in range(300):
                m.score_candidates(*args)
            times[idx if r%2==0 else 1-idx].append((time.perf_counter()-start)*1000/300)
    med=[statistics.median(t) for t in times]
    print(json.dumps(dict(old_ms=times[0],new_ms=times[1],old_median_ms=med[0],
          new_median_ms=med[1],overhead_ratio=med[1]/med[0],candidate_count=48,
          vocab_size=50257,d_state=256,reps=8,calls_per_rep=300,threads=torch.get_num_threads()),sort_keys=True))


if __name__=='__main__':
    main()
