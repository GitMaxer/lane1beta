"""Archived mathematical replay with bit-exact actual teacher score/W pins."""
from pathlib import Path
import hashlib,json,sys,itertools
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from native_flat_scope import require,t_sha
from local_margin_credit import waterfill
from audit_frozen_projector_drift import BLOCKS
def replay(w,lessons):
 rows=[]
 for l in lessons:
    for c in l['credit']:
      if not c['native_updated']:
          require(c['local'] is None,'unscored teacher no reconstructed update')
          continue
      z=c['local'];f=torch.tensor(z['feature'],dtype=torch.float32);require(t_sha(f)==z['feature_sha'],'actual archived physical feature')
      s=f@w;require(t_sha(s)==z['pre_score_sha'],'actual pre-score exact')
      norm=float(f.double().norm());cert=z['certificate'];h,_=waterfill(s,z['target_col'],norm,cert['stock_budget'])
      h*=cert.get('dose',1.);h*=cert['alpha'];cols=torch.where(h!=0)[0];old=w[:,cols].clone()
      if len(cols) and not cert['rounded_rejected']:
        w[:,cols]=(old.double()+f.double()[:,None]/norm*h[cols][None,:]).to(w)
      require(t_sha(f@w)==z['post_score_sha'],'actual post-score exact')
      require(int((w[:,cols]!=old).any(0).sum())==z['changed_columns'],'actual changed cols')
      rows.append(dict(source=l['sid'],target=c['target'],pre=z['pre_score_sha'],post=z['post_score_sha'],columns=z['changed_columns']))
    if 'bank_write'in l:require(t_sha(w)==l['bank_write']['after_W'],'actual private per-lesson W exact')
 return rows
def audit(q,w1,w3,srcs):
 out=[]
 for sid in srcs:
    a=q['evaluations']['B1'][sid];b=q['evaluations']['B3'][sid]
    r1,r3=a['rows'][0],b['rows'][0]
    f1,f3=(torch.tensor(z['feature'],dtype=torch.float32)for z in(r1,r3))
    require(t_sha(f1)==r1['feature_sha']and t_sha(f3)==r3['feature_sha'],'actual feature hash')
    s1=f1@w1;s3=f3@w3;require(t_sha(s1)==r1['scores_sha']and t_sha(s3)==r3['scores_sha'],'actual full score hash')
    target=r1['target'];eos=50256;require(target==r3['target'],'exact fixed first target')
    n=s3.clone();n[target]=-torch.inf;n[eos]=-torch.inf;rival=int(n.argmax())
    row=dict(source=sid,train=sid.startswith('train'),B1_correct=a['correct'],B3_correct=b['correct'],B1_first=int(s1.argmax()),B3_first=int(s3.argmax()),target=target,rival=rival,blocks={},subsets=[])
    if t_sha(w1)==t_sha(w3):
      for ri in (eos,rival):
        dw=w3[:,target].double()-w3[:,ri].double();df=f3.double()-f1.double();changes={k:float(df[l:r]@dw[l:r])for k,(l,r)in BLOCKS.items()};m1=float(s1[target]-s1[ri]);m3=float(s3[target]-s3[ri]);err=abs(sum(changes.values())-(m3-m1))
        require(err<1e-5,'additive block margin attribution tolerance');row['blocks'][str(ri)]=dict(delta_margin=m3-m1,parts=changes,abs_residual=err)
      for mask in range(32):
        f=f3.clone()
        for j,(k,(l,r))in enumerate(BLOCKS.items()):
          if mask>>j&1:f[l:r]=f1[l:r]
        z=f@w3;other=z.clone();other[target]=-torch.inf
        row['subsets'].append(dict(mask=mask,winner=int(z.argmax()),correct_first=bool(z.argmax()==target),margin=float(z[target]-other.max())))
    out.append(row)
 return out
def run(archive,manifest,actual,assets):
 m=json.loads(manifest.read_text());e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed'])
 bundle,_=prepare(e,tuple(sorted(e.id_to_token)),archive,m['archive_sha'])
 try:w=(bundle.columns/bundle.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous()
 finally:bundle.close()
 raw=actual.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored']and x['seed']==m['seed'],'completed actual archive')
 q=x['B_arms']['source_synaptic_bank'];source_sha=t_sha(w);rows=replay(w,x['A_lessons']);require(t_sha(w)==q['base_W'],'actual final common A W exact')
 old=w.clone();private=w.clone();b1=replay(private,q['lessons'][:len(x['B'])]);first=private.clone();cross=q['observed_score_crossover'];require(t_sha(first)==cross['B1_W_pins']['new'],'actual private B1 W exact')
 b3=replay(private,q['lessons'][len(x['B']):]);require(t_sha(private)==cross['B3_W_pins']['new'],'actual private B3 W exact')
 a=audit(q,old,old,x['A']+x['AH']);b=audit(q,first,private,x['B']+x['BH'])
 return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),initial_W=source_sha,common_A_W=t_sha(old),B1_W=t_sha(first),B3_W=t_sha(private),A_updates=rows,B1_updates=b1,B3_later_updates=b3,old=a,new=b,no_physical_replay=True,no_native_return=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
