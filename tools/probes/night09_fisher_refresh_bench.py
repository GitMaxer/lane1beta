"""CPU anchor refresh conservation and latency, no native GPU or learning."""
import json
import statistics
import subprocess
import time

import torch

from ziwago.learning.local_fisher import SparseFisherAnchor
from ziwago.organism.trainer_handoff import data_sha256

BASELINE='6a96b858cf2ecc0ca84bc3a9ee229e640f9ae02f'


def main():
    # Use local exact baseline source. Package context for its relative import.
    namespace={'__package__':'ziwago.learning'}
    source=subprocess.check_output(['git','show',BASELINE+':ziwago/learning/local_fisher.py']).decode()
    exec(compile(source,'<baseline-fisher>','exec'),namespace)
    g=torch.Generator().manual_seed(7)
    w=torch.randn(256,50257,generator=g)
    # Unique deterministic spread contacts in a representative dense bank.
    keys=[(i%256,(i*101)%50257) for i in range(4096)]
    assert len(set(keys))==len(keys)
    old=namespace['SparseFisherAnchor']();new=SparseFisherAnchor()
    for m in (old,new):
        m.fisher={k:float(i+1) for i,k in enumerate(keys)}
        m.anchor={k:0. for k in keys}
        assert m.refresh_anchor(w)==len(keys)
    expected=data_sha256(old.export_state_dict())
    assert data_sha256(new.export_state_dict())==expected
    values=[[],[]]
    for rep in range(8):
        for i,m in enumerate((old,new) if rep%2==0 else (new,old)):
            start=time.perf_counter()
            for _ in range(20):
                m.refresh_anchor(w)
            values[i if rep%2==0 else 1-i].append((time.perf_counter()-start)*1000/20)
    med=[statistics.median(v) for v in values]
    assert data_sha256(old.export_state_dict())==data_sha256(new.export_state_dict())==expected
    print(json.dumps(dict(old_ms=values[0],new_ms=values[1],old_median_ms=med[0],
          new_median_ms=med[1],speedup=med[0]/med[1],state_sha=expected,
          geometry=list(w.shape),entries=len(keys),threads=torch.get_num_threads(),
          reps=8,calls_per_rep=20),sort_keys=True))


if __name__=='__main__':
    main()
