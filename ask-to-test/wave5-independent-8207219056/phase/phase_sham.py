"""Sparse deterministic train-only angular/norm sham on distractor coordinates."""
import hashlib,math,torch
from phase_error import contrast
def require(v,m):
 if not v:raise RuntimeError(m)
def sham(e,target_col,eos_col,role,lesson_id,position):
 z,ref=contrast(e,target_col,eos_col,role)
 if role!='ONSET':return e,dict(ref,sham=True,matched_cosine=1.,actual_cosine=1.)
 ed=e.double();zd=z.double();n=ed.norm()
 cos=float(ed@zd/(n*zd.norm()));cos=min(1.,max(-1.,cos))
 # Fixed SHA-selected independent distractors; exclude actual teacher and EOS.
 cols=[];i=0
 while len(cols)<4:
  h=hashlib.sha256(f'ask-wave5-phase-sham-v1|{lesson_id}|{position}|{i}'.encode()).digest()
  k=int.from_bytes(h[:8],'big')%len(e);i+=1
  if k not in cols and k not in (target_col,eos_col):cols.append(k)
 u=torch.tensor([1.,-1.,1.,-1.],dtype=torch.float64)
 # Project onto nullspace of local base error and constant vector; preserves
 # zero sum for the tangent and exact orthogonality while remaining sparse.
 A=torch.stack([ed[cols],torch.ones(4,dtype=torch.float64)])
 _,s,Vh=torch.linalg.svd(A,full_matrices=True);rank=int((s>s[0]*1e-12).sum());Q=Vh[rank:].T
 u=Q@(Q.T@u)
 if float(u.norm())<1e-10:u=Q[:,0]
 v=torch.zeros_like(ed);v[cols]=u/u.norm()
 out=(n*(cos*ed/n+math.sqrt(max(0.,1.-cos*cos))*v)).float()
 actual_cos=float(ed@out.double()/(n*out.double().norm()))
 require(abs(float(out.double().norm()/n)-1.)<2e-6 and abs(actual_cos-cos)<2e-6 and abs(float(ed@v))<1e-10,'matched angular and norm sham')
 return out,dict(ref,sham=True,matched_cosine=cos,actual_cosine=actual_cos,actual_distractors=cols,sham_norm=float(out.double().norm()),sham_teacher_contrast=float(out[target_col]-out[eos_col]),sham_tangent_base_dot=float(ed@v))
