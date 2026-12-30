"""Exact canonical whole-code identity and packed factor cosine audit."""
import numpy as np
from factorized_bipolar import FactorizedBipolar
from osc_recognition import require
POPC=np.array([i.bit_count()for i in range(256)],dtype=np.uint8)
def canonical(s):
 require(type(s)is FactorizedBipolar,'fixed tensor codebook');parts=[];sign=np.zeros(s.vocab,dtype=np.uint8);dups=[]
 for b in s.books:
  flip=(b[:,0]&1)==0;sign^=flip.astype(np.uint8);v=np.where(flip[:,None],np.bitwise_not(b),b);parts.append(v);dups.append(s.vocab-len({x.tobytes()for x in b}))
 canonical=np.concatenate(parts,axis=1);whole={};base={};duplicates=antipodal=0
 for i,x in enumerate(canonical):
  k=x.tobytes();j=sign[i];full=(k,int(j));duplicates+=full in whole;whole[full]=i;antipodal+=(k,1-int(j))in whole;base[k]=i
 return dict(component_duplicates=dups,exact_duplicate_rows=duplicates,antipodal_rows=antipodal,canonical_signless_distinct=len(base),whole_distinct=len(whole))
def scores(s,idx):
 require(type(idx)is int and 0<=idx<s.vocab,'exact codebook row');z=np.ones(s.vocab,dtype=np.int64)
 for b,d in zip(s.books,s.shape):
  dist=np.sum(POPC[np.bitwise_xor(b,b[idx])],axis=1,dtype=np.int64);z*=d-2*dist
 return z
