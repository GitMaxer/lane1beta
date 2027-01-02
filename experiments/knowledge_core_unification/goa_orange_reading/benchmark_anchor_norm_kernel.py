"""Equivalent outward FP64 scalar norm setup-kernel comparison."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .multi_screen import _upper_norm64
from .repeated_interaction import _scalar_source_norm_upper,U64
from .role_screen import _gamma

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 rng=np.random.default_rng(42);rows=[]
 for d in (24,64,160):
  vectors=rng.normal(size=(4096,d)).astype(np.float32);f=1.+_gamma(2*d+4,U64)+16*U64
  st=time.process_time_ns();old=np.array([float(_upper_norm64(v))for v in vectors]);old_ms=(time.process_time_ns()-st)/1e6
  st=time.process_time_ns();new=np.array([_scalar_source_norm_upper(v,f)for v in vectors]);new_ms=(time.process_time_ns()-st)/1e6
  reference=np.linalg.norm(vectors.astype(np.float64),axis=1)
  assert np.all(new>=reference-1e-14)
  rows.append(dict(width=d,rows=len(vectors),old_cpu_ms=old_ms,new_cpu_ms=new_ms,min_new_minus_old=float((new-old).min()),max_new_minus_old=float((new-old).max()),bounds_above_reference=int(np.sum(new>=reference))))
 a.output.write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
