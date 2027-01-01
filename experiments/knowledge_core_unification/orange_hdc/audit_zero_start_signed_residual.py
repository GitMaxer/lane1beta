"""Archived actual first-score residual adaptation, source-scoped and guarded."""
from pathlib import Path
import hashlib,json,sys
import torch
import panel as rp
from native_flat_scope import require,t_sha
from audit_onset_binding_alternatives import transform
from audit_onset_transition_jacobian import basis
from fast_compact_tdr import E
from compact_palette_credit import load_compact
from audit_exact_credit_replay import replay
from local_margin_credit import waterfill,guarded_scale,gaps
MODES=('native_full','raw_residual','absolute_residual','signed_residual')
def run(actual,palette,manifest,assets,tmp):
 raw=actual.read_bytes();x=json.loads(raw);m=json.loads(manifest.read_text());require(x['status']=='complete'and x['root_restored'],'complete actual original owner')
 a=x['B_arms']['source_synaptic_bank'];E0=basis(x['seed'],x['shape'],assets,tmp);e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);p=load_compact(palette,e,m['archive_sha']);W=torch.zeros(516,50257);W[128:384]=p.base;replay(W,x['A_lessons']);require(t_sha(W)==a['base_W'],'exact original frozen common W')
 panel={q.source_id:q for q in rp.source_panel()};ids=x['A']+x['AH'];train=x['A'];obs={}
 for phase in ('B1','B3'):
    obs[phase]={}
    for sid in ids:
      q=a['evaluations'][phase][sid]['rows'][0];f=torch.tensor(q['feature'],dtype=torch.float32);require(t_sha(f)==q['feature_sha']and t_sha(f@W)==q['scores_sha'],'exact actual original source W and free feature')
      obs[phase][sid]=(f,q['target'])
 budget={}
 for l in x['A_lessons']:
    if l['wave']==6:
      cr=l['credit'][0];require(cr['local']is not None,'actual source original ONSET budget');budget[l['sid']]=cr['local']['certificate']['stock_budget']
 out={}
 for mode in MODES:
    M=W.clone()if mode=='native_full'else torch.zeros(256,50257);cols=torch.empty(0,dtype=torch.int64)
    def channel(f,sid):
      if mode=='native_full':return f
      kind={'raw_residual':'raw_square','absolute_residual':'absolute_linear','signed_residual':'signed_linear'}[mode]
      return transform(f,sid,0,kind,E0,panel)[128:384].contiguous()
    def score(f,sid):
      if mode=='native_full':return f@M
      z=f@W
      if len(cols):z[cols]+=channel(f,sid)@M[:,cols]
      return z
    for ph in obs.values():
      for sid,(f,y)in ph.items():require(torch.equal(score(f,sid).view(torch.int32),(f@W).view(torch.int32)),'zero start exact original full score')
    hist=torch.stack([channel(obs['B1'][s][0],s)for s in train]);labels=torch.tensor([obs['B1'][s][1]for s in train]);updates=[]
    for sid in train:
      f,y=obs['B3'][sid];z=channel(f,sid);ss=score(f,sid);n=float(z.double().norm());h,_=waterfill(ss,y,n,budget[sid]);prior=torch.stack([score(obs['B1'][s][0],s)for s in train]);direction=z.double()/n;projected=hist.double()@direction;alpha,floor,positive=guarded_scale(prior,labels,projected,h);h*=alpha;changed=torch.where(h!=0)[0];old=M[:,changed].clone()
      oldcols=cols.clone()
      if len(changed):M[:,changed]=(old.double()+direction[:,None]*h[changed][None,:]).to(M)
      if mode!='native_full':cols=torch.cat((cols,changed)).unique(sorted=True)
      candidate=torch.stack([score(obs['B1'][s][0],s)for s in train]);post=gaps(candidate,labels);bad=bool(((post[positive]<floor[positive]-4e-6)|(post[positive]<=0)).any());applied=float((M[:,changed]-old).double().norm())
      if bad or applied>budget[sid]+2e-6:
        M[:,changed]=old;cols=oldcols;applied=0.
      updates.append(dict(source=sid,alpha=alpha,applied=applied,rejected=bad,changed=len(changed)))
    rows=[]
    for phase in ('B1','B3'):
      for sid,(f,y)in obs[phase].items():
        s=score(f,sid);v=s.clone();v[y]=-torch.inf
        rows.append(dict(phase=phase,source=sid,train=sid in train,target=y,winner=int(s.argmax()),correct=bool(s.argmax()==y),margin=float(s[y]-v.max())))
    if mode=='native_full':cc=torch.where((M.view(torch.int32)!=W.view(torch.int32)).any(0))[0]
    else:cc=torch.where((M.view(torch.int32)!=0).any(0))[0]
    out[mode]=dict(rows=rows,updates=updates,changed_columns=len(cc),logical_changed_bytes=len(cc)*(M.shape[0]*4+8),base_W_exact=t_sha(W)==a['base_W'])
 return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),actual_base_W=a['base_W'],modes=out,no_native_return=True,zero_start_exact=True,old_source_scope_only=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
