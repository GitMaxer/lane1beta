"""Synthetic event mask contract only; actual physical receipts audited separately."""
from hashlib import sha256
import numpy as np
import pytest
if __package__:
 from .carrier import first_three
else:
 from carrier import first_three

def packed(a):
 a=np.asarray(a);raw=a.tobytes();return dict(shape=list(a.shape),dtype=a.dtype.str,data=raw.hex(),sha=sha256(raw).hexdigest())

def fixture(z0=(1,3,7,10),z1=(2,4,8,11)):
 frames=[]
 for i in range(24):
  sp=np.zeros((2,1,128),'f4');src=np.full((1,128),-1,'i8')
  for z,ii in enumerate((z0,z1)):
   if i in ii:sp[z,0,0]=1;src[0,z]=z
  frames.append(dict(tick=i+1,active=[0,1],spikes=packed(sp),source=packed(src)))
 return frames

def test_first_three_independent_columns_fixed24():
 x=first_three(fixture());assert x.shape==(24,2,7)
 assert np.flatnonzero(x[:,0].any(1)).tolist()==[1,3,7]
 assert np.flatnonzero(x[:,1].any(1)).tolist()==[2,4,8]
 assert x.sum()==42

def test_insufficient_or_missing_windows_refuse():
 with pytest.raises(ValueError):first_three(fixture(z0=(1,3)))
 with pytest.raises(ValueError):first_three(fixture()[:-1])
 # A spike without own-column winner does not create branch opportunity.
 f=fixture(z0=(1,3,7));s=np.full((1,128),-1,'i8');s[0,1]=1;f[7]['source']=packed(s)
 with pytest.raises(ValueError):first_three(f)

def test_verified_physical_field_summary():
 import json
 from pathlib import Path
 x=json.loads(Path(__file__).with_name('actual.json').read_text());assert len(x)==3 and sum(p['physical_ticks'] for p in x)==1946
 allrows=[r for p in x for r in p['records']];assert len(allrows)==12 and sum(r['physical_pair_qualified'] for r in allrows)==8
 new=[r for r in allrows if r['phase']=='B'];assert len(new)==6
 def ok(r,mode):return any(a['mode']==mode and a.get('correct') and a.get('eos') for a in r['arms'])
 assert sum(ok(r,'event') for r in new)==4 and sum(ok(r,'neutral') for r in new)==0 and sum(ok(r,'sham') for r in new)==1
 assert sum(r['physical_pair_qualified'] and ok(r,'event') and not ok(r,'neutral') and not ok(r,'sham') for r in new)==3
