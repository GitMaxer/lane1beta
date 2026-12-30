#!/usr/bin/env python3
"""Verify represented support/rank of every frozen R15 actual matrix."""
import argparse,collections,gzip,json
from pathlib import Path
import numpy as np
import adaptive_family_geometry as R
from source_protocol_common import canonical,require

def main():
 p=argparse.ArgumentParser();p.add_argument('archives',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();res=[]
 for path in a.archives:
  counts=collections.Counter();maxnz=collections.Counter();maxrank=collections.Counter()
  for line in gzip.open(path/'receipts.jsonl.gz','rt'):
   r=json.loads(line)
   if r['kind']!='cal_family':continue
   m=r['mode'];A=np.array(r['matrix']);counts[m]+=1;nz=int(np.count_nonzero(A));maxnz[m]=max(maxnz[m],nz)
   if m=='rank2_raw':
    require(A.shape==(1,8,193) and np.count_nonzero(A[:,:,sorted(set(range(193))-set(R.RAW))])==0,'rank2 raw support');rank=int(np.linalg.matrix_rank(A[0]));require(rank<=2,'actual represented rank≤2');maxrank[m]=max(maxrank[m],rank)
   else:
    require(nz<=80,'actual represented sparse coefficient capacity');width=5 if m=='typed_local_poly'else 10
    require(A.shape==((2 if m=='typed_local_poly'else 1),8,193)and np.max(np.count_nonzero(A,axis=2))<=width,'actual per-output sparse bank capacity')
    if m.endswith('_raw'):require(np.count_nonzero(A[:,:,sorted(set(range(193))-set(R.RAW))])==0,'actual raw feature subset')
    if m.startswith('shared_dense'):require(np.count_nonzero(np.any(A[0]!=0,axis=0))<=10,'actual dense common10-coordinate support')
  res.append(dict(archive=path.name,matrix_counts=dict(counts),max_nonzero_coefficients=dict(maxnz),rank2_max_rank=dict(maxrank),deployment_feature_multiplications_reuse=176,reference_feature_multiplications=232,weight_mac_deployed=80,reference_matrix_verification_mac=1544))
 a.out.write_text(canonical(res)+'\n');print(canonical(res))
if __name__=='__main__':main()
