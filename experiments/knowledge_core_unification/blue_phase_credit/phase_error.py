"""Bounded local native onset target/EOS contrast candidate; not inference masking."""
import math,torch
EOS=50256
def req(v,m):
 if not v:raise ValueError(m)
def contrast(e,target_col,eos_col,role,blend=.5):
 req(type(e)is torch.Tensor and e.dtype==torch.float32 and e.device.type=='cpu'and e.ndim==1 and bool(torch.isfinite(e).all()) and float(e.norm())>0,'actual eventful native error')
 req(type(target_col)is int and type(eos_col)is int and 0<=target_col<len(e)and 0<=eos_col<len(e)and role in ('ONSET','CONTINUE','STOP') and blend==.5,'fixed phase policy')
 if role!='ONSET':
  return e,dict(modified=False,contrast_ratio=1.,native_norm=float(e.double().norm()),candidate_norm=float(e.double().norm()))
 req(target_col!=eos_col,'actual content teacher onset')
 pair=torch.zeros_like(e);pair[target_col]=1.;pair[eos_col]=-1.
 en=e.double().norm();z=(1-blend)*e.double()+blend*(en/math.sqrt(2.))*pair.double()
 z=(z*(en/z.norm())).float()
 nn=float(z.double().norm());before=float(e[target_col]-e[eos_col]);after=float(z[target_col]-z[eos_col])
 req(abs(nn-float(en))<=2e-6*float(en)and before>0,'local matched error norm and true teacher direction')
 return z,dict(modified=True,contrast_ratio=after/before,native_norm=float(en),candidate_norm=nn,teacher_target_contrast=before,candidate_target_contrast=after)
