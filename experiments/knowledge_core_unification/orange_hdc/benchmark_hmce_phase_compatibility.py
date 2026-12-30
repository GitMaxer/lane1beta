import json,sys,hashlib,statistics
from pathlib import Path
import numpy as np
import torch
import panel as rp
from hmce_identity_factor import OpaqueIdentityFactor,ib
from test_hmce_identity_factor import witness
from native_context_map import typed_mask,atom
from native_identity_map import ANCHOR
from native_flat_scope import require,t_sha
from relation_acquisition import A,B

def raw_feature(r):
 x=torch.tensor(r['feature'],dtype=torch.float32);require(t_sha(x)==r['feature_sha']and r['eventful'],'actual physical feature SHA');return x.numpy()
def get_basis(rows):
 z=np.stack(rows).astype(np.float64);u,s,vt=np.linalg.svd(z,full_matrices=False);rank=int((s>max(s[0]*1e-7,1e-12)).sum());return vt[:rank],rank

def project(x,basis):
 f=x.astype(np.float64);y=f-basis.T@(basis@f);return y/np.linalg.norm(y)*np.linalg.norm(f)

def run(path):
 raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['seed']==8921,'completed actual owner receipt');p={q.source_id:q for q in rp.source_panel()};a=x['arms']['typed']['evaluations']['A6'];bound=[];inverse=[];common=[];migration=[]
 ledger=ib.IdentityBinding(namespace='Lane-HMCE-Orange-compat');adapter=OpaqueIdentityFactor(ledger,9141,516);obs,pin=witness(ledger,'ref0',0,'refMia','Mia',group='g0');adapter.set_reference(obs,pin);ref=adapter.issue(obs,pin)
 alias,ap=witness(ledger,'ref1',0,'refMia','Miya','giver','g1');ar=adapter.issue(alias,ap);require(ref.values==ar.values and adapter.current(ref,obs,pin),'alias atom current');ledger.revoke('ref0',pin);require(not adapter.current(ref,obs,pin)and adapter.current(ar,alias,ap)and ar.values==adapter.issue(alias,ap).values,'warm cache revoke independent alias')
 # Migration result uses independent current opaque alias and existing exact A typed context mask. The reference factor is all ones.
 global_north=typed_mask(516,'giver','north archive','partner','typed').numpy()
 for sid in A:
  r=a[sid];require(r['correct'],'complete old A source');q=p[sid];m=typed_mask(516,q.cue.role,q.context.literal,q.operation,'typed').numpy()
  for v in r['rows']:
   z=raw_feature(v);u=z*m;bound.append(z);inverse.append(u);common.append(u*global_north);candidate=u*m*ar.vector();require(np.array_equal(z,candidate),'opaque anchored A scorer vector exact');migration.append(candidate)
 X=np.stack(bound);Q,rank=get_basis(bound);Qr,rr=get_basis(inverse);Qg,rg=get_basis(common)
 rng=np.random.default_rng(9141);W=rng.normal(0,.01,(516,50257)).astype(np.float32);base=X@W;require(np.array_equal(base,np.stack(migration)@W),'fixed synthetic full-vocab migration score exact');cols=np.arange(100,132);h=rng.normal(0,.002,len(cols)).astype(np.float32);rows=[]
 for sid in B:
  r=a[sid];q=p[sid];z=raw_feature(r['rows'][0]);relative=atom(516,'source-cue-identity',q.cue.literal)*atom(516,'source-cue-identity',ANCHOR);z=z*relative.numpy();
  for name,basis in(('bound',Q),('raw_wrong',Qr),('one_global_wrong',Qg)):
   direction=project(z,basis);move=float(np.max(np.abs(X.astype(np.float64)@direction)));w=W.copy();w[:,cols]=(w[:,cols].astype(np.float64)+direction[:,None]*h.astype(np.float64)[None,:]).astype(np.float32);delta=float(np.max(np.abs(X@w-base)));rows.append(dict(source=sid,mode=name,max_bound_row_projection=move,rounded_full_vocab_motion=delta,actual_B_support=float(z.astype(np.float64)@direction)/float(z.astype(np.float64)@z)))
 return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),bound_rank=rank,raw_rank=rr,global_rank=rg,old_training_rows=len(X),exact_synthetic_logits=base.size,alias_warm_revoked_refused=True,independent_alias_current=True,rows=rows)
if __name__=='__main__':
 p=Path(sys.argv[1]);p.write_text(json.dumps(run(Path(sys.argv[2])),indent=2)+'\n')
