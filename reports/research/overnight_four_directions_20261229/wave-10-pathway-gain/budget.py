import math,bisect
def choose(mismatch,reference,ne=None):
 if not reference or not math.isfinite(float(mismatch)):raise ValueError('invalid calibration')
 v=sorted(float(x) for x in reference)
 if not all(math.isfinite(x) for x in v):raise ValueError('invalid calibration')
 rank=bisect.bisect_right(v,float(mismatch))/len(v)
 p=min(4,1+int(4*rank))
 if ne is not None:
  if not math.isfinite(float(ne)) or ne<0:raise ValueError('invalid NE')
  p=min(4,p+int(ne>=.65))
 return p
def mismatch_for(p):
 if type(p) is not int or not 1<=p<=4:raise ValueError('invalid budget')
 return (0.,.2,.4,.7)[p-1]
def admit(returned,source,witness,counts):
 if counts.get(source)!=1:return None
 candidates=[i for i in dict.fromkeys(returned) if witness.get(i)==source]
 return candidates[0] if len(candidates)==1 else None
