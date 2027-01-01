"""Actual archived native ONSET feature transition reconstruction and analytic sensitivity."""
import hashlib,json,sys,tempfile,shutil,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import panel as rp
from native_flat_scope import require,t_sha
from native_identity_map import identity_mask
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from fast_compact_tdr import E
from compact_palette_credit import load_compact
from audit_exact_credit_replay import replay
def basis(seed,shape,assets,tmp):
    with tempfile.TemporaryDirectory(prefix='orange-hdc201-',dir=tmp)as d:
      p=Path(d)/'data'/'gpt2';p.mkdir(parents=True)
      for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,p/n)
      core=ZiwagoPureSynapticDialogueOrganismV14(root=Path(d),workers=1,cpu_threads=1,seed=seed,cortical_shape=tuple(shape),speech_representation='coincidence',collect_telemetry=False)
      try:
        l=core.spiking_language_loop
        require(l.d_features==516 and l.architecture_id=='mesh-coincidence-v1-64x2-history'and l.trace_control=='native' and l._active_role_aligned_trace is None,'actual original native onset definition')
        q=l.mesh_vector_encoder.reshape(-1,128,l.mesh_vector_dim).sum(0).detach().cpu().contiguous().clone()
        return q
      finally:core.close()
def bind(u,E0):return F.normalize((torch.cat((u,torch.zeros_like(u)))@E0).square(),dim=0)
def deriv(u,M):
    z=u@M;s=z*z;n=float(s.norm());require(n>1e-12,'nondegenerate binding')
    b=s/n;J=(2*z[:,None]*M.T);J=(J-b[:,None]*(b@J)[None,:])/n
    return b,J
def run(actual,palette,manifest,assets,tmp):
 raw=actual.read_bytes();x=json.loads(raw);m=json.loads(manifest.read_text());require(x['status']=='complete'and x['root_restored']and x['seed']==m['seed'],'actual complete source')
 a=x['B_arms']['source_synaptic_bank'];all_lessons=x['A_lessons']+a['lessons']
 require(all(float(c['native'].get('mesh_vector_encoder_applied_delta_norm',0.))==0. and float(c['native'].get('temporal_encoder_applied_delta_norm',0.))==0. for l in all_lessons for c in l['credit']),'actual encoder delta zero in source archived lessons')
 E0=basis(x['seed'],x['shape'],assets,tmp);M=E0[:64].double();e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);p=load_compact(palette,e,m['archive_sha'])
 W=torch.zeros(516,50257);W[128:384]=p.base;replay(W,x['A_lessons']);require(t_sha(W)==a['base_W'],'actual exact frozen A W')
 ps={q.source_id:q for q in rp.source_panel()};out=[]
 for sid in x['A']+x['AH']:
    q=ps[sid];mask=identity_mask(516,q.cue.role,q.context.literal,q.operation,q.cue.literal,'identity_context');r1=a['evaluations']['B1'][sid]['rows'][0];r3=a['evaluations']['B3'][sid]['rows'][0]
    f1,f3=(torch.tensor(r['feature'],dtype=torch.float32)for r in (r1,r3));require(t_sha(f1)==r1['feature_sha']and t_sha(f3)==r3['feature_sha'],'actual source actual feature proof')
    t1=f1*mask;t3=f3*mask;u1,u3=t1[:64],t3[:64];b1,b3=bind(u1,E0),bind(u3,E0)
    eq1=torch.equal(b1.view(torch.int32),t1[128:384].view(torch.int32));eq3=torch.equal(b3.view(torch.int32),t3[128:384].view(torch.int32));require(eq1 and eq3,'exact actual observed onset transition bytes')
    s1=f1@W;s3=f3@W;require(t_sha(s1)==r1['scores_sha']and t_sha(s3)==r3['scores_sha'],'exact frozen actual full score')
    target=r1['target'];v=s3.clone();v[target]=-torch.inf;v[50256]=-torch.inf;rival=int(v.argmax());dw=(W[128:384,target].double()-W[128:384,rival].double())*mask[128:384].double()
    d=u3.double()-u1.double();B1,J=deriv(u1.double(),M);B3,_=deriv(u3.double(),M);db=(b3-b1).double();pred=J@d
    linear=float(dw@pred);actual=float(dw@db)
    acc=torch.zeros_like(d)
    for k in range(65):
      u=u1.double()+d*(k/64);_,j=deriv(u,M);weight=1 if k in(0,64)else 4 if k%2 else 2;acc+=weight*(dw@j)
    contributions=(acc/192)*d;integration=float(contributions.sum());residual=abs(actual-integration)
    require(residual<1e-5,'actual integration margin residual')
    out.append(dict(source=sid,retained=a['evaluations']['B3'][sid]['correct'],basis_exact=True,afferent_delta=float(d.norm()),transition_delta=float(db.norm()),linear_delta=float(pred.norm()),jacobian_relative_error=float((pred-db).norm()/db.norm().clamp_min(1e-12)),transition_margin_actual=actual,transition_margin_linear=linear,path_integral=integration,integral_residual=residual,top_afferent_contributors=[dict(coord=int(j),delta=float(contributions[j]))for j in torch.argsort(contributions.abs(),descending=True)[:8]],antipodal_binding_exact=bool(torch.equal(bind(u1,E0).view(torch.int32),bind(-u1,E0).view(torch.int32)))))
 return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),basis_sha=t_sha(E0),basis_shape=list(E0.shape),rows=out,no_native_return=True,detached_path_integral=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
