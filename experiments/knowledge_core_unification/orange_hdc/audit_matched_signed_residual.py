"""Equal represented norm synchronized detached residual comparison."""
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
from audit_zero_start_signed_residual import MODES
class Arm:
 def __init__(self,mode,W,E0,panel,obs,train):
    self.mode=mode;self.W=W;self.E0=E0;self.panel=panel;self.obs=obs;self.train=train;self.M=W.clone()if mode=='native_full'else torch.zeros(256,50257);self.cols=torch.empty(0,dtype=torch.int64);self.updates=[]
    self.hist=torch.stack([self.channel(obs['B1'][s][0],s)for s in train]);self.labels=torch.tensor([obs['B1'][s][1]for s in train])
 def channel(self,f,sid):
    if self.mode=='native_full':return f
    return transform(f,sid,0,{'raw_residual':'raw_square','absolute_residual':'absolute_linear','signed_residual':'signed_linear'}[self.mode],self.E0,self.panel)[128:384].contiguous()
 def score(self,f,sid):
    if self.mode=='native_full':return f@self.M
    z=f@self.W
    if len(self.cols):z[self.cols]+=self.channel(f,sid)@self.M[:,self.cols]
    return z
 def prior(self):return torch.stack([self.score(self.obs['B1'][s][0],s)for s in self.train])
 def direction(self,sid,budget):
    f,y=self.obs['B3'][sid];z=self.channel(f,sid);n=float(z.double().norm());h,_=waterfill(self.score(f,sid),y,n,budget);d=z.double()/n;alpha,floor,positive=guarded_scale(self.prior(),self.labels,self.hist.double()@d,h);return h*alpha,d,floor,positive
 def stage(self,z,common):
    h,d,floor,positive=z;h=h*(common/max(float(h.norm()),1e-30));c=torch.where(h!=0)[0];old=self.M[:,c].clone();oldcols=self.cols.clone()
    if len(c):self.M[:,c]=(old.double()+d[:,None]*h[c][None,:]).to(self.M)
    if self.mode!='native_full':self.cols=torch.cat((self.cols,c)).unique(sorted=True)
    post=gaps(self.prior(),self.labels);bad=bool(((post[positive]<floor[positive]-4e-6)|(post[positive]<=0)).any());applied=float((self.M[:,c]-old).double().norm())
    return dict(c=c,old=old,oldcols=oldcols,bad=bad,applied=applied)
 def rollback(self,r):
    self.M[:,r['c']]=r['old'];self.cols=r['oldcols']
 def finalize(self):
    rows=[]
    for phase in ('B1','B3'):
      for sid,(f,y)in self.obs[phase].items():
        s=self.score(f,sid);v=s.clone();v[y]=-torch.inf;rows.append(dict(phase=phase,source=sid,train=sid in self.train,winner=int(s.argmax()),target=y,correct=bool(s.argmax()==y),margin=float(s[y]-v.max())))
    c=torch.where(((self.M.view(torch.int32)!=self.W.view(torch.int32))if self.mode=='native_full'else(self.M.view(torch.int32)!=0)).any(0))[0]
    return dict(rows=rows,updates=self.updates,changed_columns=len(c),logical_changed_bytes=len(c)*(self.M.shape[0]*4+8))
def run(actual,palette,manifest,assets,tmp):
 raw=actual.read_bytes();x=json.loads(raw);m=json.loads(manifest.read_text());require(x['status']=='complete'and x['root_restored'],'complete actual original owner')
 source_arm=x['B_arms']['source_synaptic_bank'];E0=basis(x['seed'],x['shape'],assets,tmp);e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);p=load_compact(palette,e,m['archive_sha']);W=torch.zeros(516,50257);W[128:384]=p.base;replay(W,x['A_lessons']);require(t_sha(W)==source_arm['base_W'],'exact actual common W')
 panel={q.source_id:q for q in rp.source_panel()};ids=x['A']+x['AH'];train=x['A'];obs={}
 for phase in ('B1','B3'):
    obs[phase]={}
    for sid in ids:
      q=source_arm['evaluations'][phase][sid]['rows'][0];f=torch.tensor(q['feature'],dtype=torch.float32);require(t_sha(f)==q['feature_sha']and t_sha(f@W)==q['scores_sha'],'exact actual source first feature and full score')
      obs[phase][sid]=(f,q['target'])
 budget={l['sid']:l['credit'][0]['local']['certificate']['stock_budget']for l in x['A_lessons']if l['wave']==6}
 arms={m:Arm(m,W,E0,panel,obs,train)for m in MODES};steps=[]
 for arm in arms.values():
    for ph in obs.values():
      for sid,(f,y)in ph.items():require(torch.equal(arm.score(f,sid).view(torch.int32),(f@W).view(torch.int32)),'zero start exact')
 for sid in train:
    directions={k:a.direction(sid,budget[sid])for k,a in arms.items()};common=min(float(z[0].norm())for z in directions.values());trials={k:a.stage(directions[k],common)for k,a in arms.items()};norms=[r['applied']for r in trials.values()]
    matched=max(norms)-min(norms)<=max(2e-6,1e-5*max(norms)) and max(norms)<=budget[sid]+2e-6 and not any(r['bad']for r in trials.values())
    if not matched:
      for k,a in arms.items():a.rollback(trials[k])
    for k,a in arms.items():a.updates.append(dict(source=sid,common=common,actual_norm=trials[k]['applied']if matched else 0.,accepted=matched))
    steps.append(dict(source=sid,common=common,requested_norms={k:float(z[0].norm())for k,z in directions.items()},observed_norms={k:r['applied']for k,r in trials.items()},accepted=matched))
 require(t_sha(W)==source_arm['base_W'],'exact original frozen common W')
 return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),steps=steps,modes={k:a.finalize()for k,a in arms.items()},original_W_exact=True,no_native_return=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
