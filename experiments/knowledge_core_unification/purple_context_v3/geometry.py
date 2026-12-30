"""Source-grounded context × actual prefix phase, target-independent."""
import math
import torch
import torch.nn.functional as F
from transport import mix_native as legacy_transport,valid
THETA=.65
LEGACY=.125
MODES=('legacy','context','position','joint','sham')
def unit(x):
 n=x.norm()
 if float(n)<=1e-6:raise ValueError('degenerate tangent')
 return x/n
def project(v,*bases):
 for b in bases:v=v-torch.dot(v,b)*b
 return v
def carrier(x):
 return torch.cos(torch.arange(64,dtype=x.dtype,device=x.device)*(2*math.pi*7/64))
def transform(x,partner,prefix_length,mode):
 if not valid(x)or not valid(partner):raise ValueError('invalid native input')
 if type(prefix_length)is not int or prefix_length<0 or mode not in MODES:raise ValueError('invalid mode/prefix')
 if mode=='legacy':return legacy_transport(x,partner,'context')
 n=x.norm();u=x/n;sign=1 if prefix_length==0 else -1
 if mode=='context':t=unit(project(partner.detach(),u))
 elif mode=='position':t=sign*unit(project(carrier(x),u))
 elif mode=='sham':t=unit(project(carrier(x),u))
 else:
  c=unit(project(partner.detach(),u));p=unit(project(carrier(x),u,c))
  if abs(float(c@p))>2e-6 or abs(float(u@p))>2e-6:raise ValueError('nonorthogonal factor')
  t=unit(c+sign*p)
 y=unit(math.cos(THETA)*u+math.sin(THETA)*t)*n
 if not valid(y) or abs(float(F.cosine_similarity(x,y,dim=0))-math.cos(THETA))>2e-6 or abs(float(y.norm()-n))>2e-6:raise ValueError('transport contract')
 return y,True
