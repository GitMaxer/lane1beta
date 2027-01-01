"""Finite dimension transition kernel diagnostic, actual fixed basis and archived observed inputs."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import panel as rp
from native_flat_scope import require,t_sha
from native_identity_map import identity_mask
from audit_onset_transition_jacobian import basis,bind
MODES=('square','centered_square','signed_linear','absolute_linear','mixed_128')
def enc(z):
    s=z.square();c=s-s.mean(-1,keepdim=True);n=F.normalize
    a=n(z[...,:128],dim=-1);y=s[...,128:];y=n(y-y.mean(-1,keepdim=True),dim=-1)
    return dict(square=n(s,dim=-1),centered_square=n(c,dim=-1),signed_linear=n(z,dim=-1),absolute_linear=n(z.abs(),dim=-1),mixed_128=torch.cat((a,y),dim=-1)/np.sqrt(2.))
def theory(r):
    return dict(square=(1+2*r*r)/3,centered_square=r*r,signed_linear=r,absolute_linear=2/np.pi*(np.sqrt(max(0,1-r*r))+r*np.arcsin(r)),mixed_128=(r+r*r)/2)
def control(M,seed,label):
    g=torch.Generator().manual_seed(seed);out=[]
    for r in (-1.,-.75,-.5,-.25,0.,.25,.5,.75,.9,.99,1.):
      u=F.normalize(torch.randn(128,64,generator=g),dim=1);v=torch.randn(128,64,generator=g);v=F.normalize(v-u*(v*u).sum(1,keepdim=True),dim=1);w=r*u+np.sqrt(max(0.,1-r*r))*v;a=enc(u@M);b=enc(w@M);th=theory(r)
      for k in MODES:
        z=(a[k]*b[k]).sum(1);out.append(dict(basis=label,seed=seed,rho=r,mode=k,mean=float(z.mean()),p95=float(torch.quantile(z,.95)),std=float(z.std()),ideal=float(th[k]),abs_theory_error=abs(float(z.mean())-th[k])))
    return out
def run(actual,assets,tmp):
 raw=actual.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored'],'complete actual original owner');E0=basis(x['seed'],x['shape'],assets,tmp);M=E0[:64];rows=[]
 for seed in(20401,20403,20407,20409):
    rows.extend(control(M,seed,'actual_native_fixed'))
    rows.extend(control(torch.randn(64,256,generator=torch.Generator().manual_seed(seed)),seed,'independent_gaussian'))
 p={q.source_id:q for q in rp.source_panel()};a=x['B_arms']['source_synaptic_bank'];data=[]
 for phase in ('B1','B3'):
    for sid,z in a['evaluations'][phase].items():
      r=z['rows'][0];f=torch.tensor(r['feature'],dtype=torch.float32);require(t_sha(f)==r['feature_sha'],'actual source first feature SHA');q=p[sid];mask=identity_mask(516,q.cue.role,q.context.literal,q.operation,q.cue.literal,'identity_context');rawf=f*mask;u=rawf[:64]
      require(torch.equal(bind(u,E0).view(torch.int32),rawf[128:384].view(torch.int32)),'actual original full onset transition proof')
      z=enc(u@M);data.append(dict(phase=phase,source=sid,identity=q.cue.literal,context=q.context.literal,train=sid.startswith('train'),u=u,z={k:v*mask[128:384]for k,v in z.items()}))
 pairs=[]
 for i,d in enumerate(data):
    for e in data[i+1:]:
      same=d['source']==e['source'];cross=d['identity']!=e['identity'] and d['context']==e['context'];kind='same_source_cross_time'if same else'same_context_cross_identity'if cross else'other'
      if kind=='other':continue
      pairs.append(dict(kind=kind,first=d['source'],second=e['source'],phase=[d['phase'],e['phase']],u_cos=float(d['u']@e['u']),cos={k:float(d['z'][k]@e['z'][k])for k in MODES}))
 return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),basis_sha=t_sha(E0),synthetic=rows,actual_pairs=pairs,no_native_return=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
