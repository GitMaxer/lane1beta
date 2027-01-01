"""Actual native basis signed geometry: tight frame and four orthogonal VSA blocks."""
import hashlib,json,sys,time,statistics
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import panel as rp
from native_flat_scope import require,t_sha
from native_identity_map import identity_mask
from audit_onset_transition_jacobian import basis,bind
def tight(M):
    A=M.double();d,U=torch.linalg.eigh(A@A.T);require(float(d.min())>1e-8,'full rank actual native afferent basis')
    Q=(U*d.rsqrt()[None,:])@U.T@A
    return Q.contiguous(),dict(min_eigen=float(d.min()),max_eigen=float(d.max()),condition=float(d.max()/d.min()),float64_isometry_error=float((Q@Q.T-torch.eye(64,dtype=torch.float64)).abs().max()),float32_isometry_error=float((Q.float()@Q.float().T-torch.eye(64)).abs().max()))
def blocks(seed):
    g=torch.Generator().manual_seed(seed);perm=torch.stack([torch.randperm(64,generator=g)for _ in range(4)]);sign=(torch.randint(0,2,(4,64),generator=g)*2-1).float();return perm,sign
def modes(M,Q,p,s):
    Qf=Q.float().contiguous()
    return {'native_signed':lambda u:F.normalize(u@M,dim=-1),'tight':lambda u:F.normalize(u@Qf,dim=-1),'orthogonal4':lambda u:(u[...,p]*s).reshape(*u.shape[:-1],256)*.5}
def run(actual,assets,tmp):
 raw=actual.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored'],'complete actual original owner');E0=basis(x['seed'],x['shape'],assets,tmp);M=E0[:64];Q,stats=tight(M);perm,sign=blocks(21001);fun=modes(M,Q,perm,sign);g=torch.Generator().manual_seed(21001);panels=[]
 for r in (-1.,-.75,-.5,0.,.5,.75,.9,.99,1.):
    u=F.normalize(torch.randn(256,64,generator=g),dim=1);v=torch.randn(256,64,generator=g);v=F.normalize(v-u*(u*v).sum(1,keepdim=True),dim=1);w=r*u+np.sqrt(max(0,1-r*r))*v;ref=(u*w).sum(1)
    for k,f in fun.items():
      a=f(u);b=f(w);error=((a*b).sum(1)-ref).abs();panels.append(dict(rho=r,mode=k,mean_error=float(error.mean()),max_error=float(error.max()),norm_error=float((a.norm(dim=1)-1).abs().max())))
 data=[];pp={q.source_id:q for q in rp.source_panel()};a=x['B_arms']['source_synaptic_bank']
 for ph in ('B1','B3'):
    for sid,z in a['evaluations'][ph].items():
      r=z['rows'][0];f=torch.tensor(r['feature'],dtype=torch.float32);require(t_sha(f)==r['feature_sha'],'actual source first feature');q=pp[sid];mask=identity_mask(516,q.cue.role,q.context.literal,q.operation,q.cue.literal,'identity_context');rawf=f*mask;u=rawf[:64]
      require(torch.equal(bind(u,E0).view(torch.int32),rawf[128:384].view(torch.int32)),'actual original binding bytes')
      data.append(dict(phase=ph,source=sid,identity=q.cue.literal,context=q.context.literal,u=u,z={k:f(u)*mask[128:384]for k,f in fun.items()}))
 pairs=[]
 for i,d in enumerate(data):
    for e in data[i+1:]:
      same=d['source']==e['source'];cross=d['identity']!=e['identity']and d['context']==e['context'];kind='same_source_cross_time'if same else'same_context_cross_identity'if cross else'other'
      if kind=='other':continue
      pairs.append(dict(kind=kind,first=d['source'],second=e['source'],u_cos=float(d['u']@e['u']),cos={k:float(d['z'][k]@e['z'][k])for k in fun}))
 times={k:[]for k in fun};u=data[0]['u']
 for j in range(200):
    for k,f in (list(fun.items())if j%2==0 else list(reversed(list(fun.items())))):
      t=time.perf_counter();z=f(u);times[k].append(time.perf_counter()-t)
 return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),basis_sha=t_sha(E0),**stats,synthetic=panels,actual_pairs=pairs,transform_median_us={k:statistics.median(v)*1e6 for k,v in times.items()},no_native_return=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
