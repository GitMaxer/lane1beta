"""Independent actual native teacher replay with external observed current W digest."""
import hashlib,json,sys,time
from pathlib import Path
import torch
from native_flat_scope import require,t_sha
from native_credit_ledger import record,validate_record
from sparse_credit_ledger import fetch,full_digest,initial_columns
from layered_projector import merge
from transition_base_scores import private_scores
from local_margin_credit import waterfill
from audit_exact_credit_replay import replay
from compact_palette_credit import load_compact
from fast_compact_tdr import E
def sparse(base,c,v,lessons):
    rows=0;peak=len(c)
    for l in lessons:
      for cr in l['credit']:
        if not cr['native_updated']:continue
        r=record(cr);f=validate_record(r);s=private_scores(f,base,c,v);require(t_sha(s)==r.pre,'actual original full pre-score')
        norm=float(f.double().norm());h,_=waterfill(s,r.target,norm,r.budget);h*=r.dose;h*=r.alpha;ids=torch.where(h!=0)[0].contiguous();old=fetch(base,c,v,ids)
        new=(old.double()+f.double()[:,None]/norm*h[ids][None,:]).to(torch.float32)if len(ids)and not r.rejected else old
        require(int((new!=old).any(0).sum())==r.changed,'actual original changed column count')
        if len(ids):
          cc,vv=merge(c,v,ids,new.contiguous());keep=(vv.view(torch.int32)!=initial_columns(base,cc).view(torch.int32)).any(0);c=cc[keep].contiguous();v=vv[:,keep].contiguous()
        peak=max(peak,len(c));require(t_sha(private_scores(f,base,c,v))==r.post,'actual original full post-score');rows+=1
    return c,v,rows,peak
def dense_base(base,c,v):
    W=torch.zeros(516,50257);W[128:384]=base;W[:,c]=v;return W
def run(actual,palette,manifest,assets):
 raw=actual.read_bytes();x=json.loads(raw);m=json.loads(manifest.read_text())
 require(x['status']=='complete'and x['root_restored']and x['seed']==m['seed'],'completed actual independent owner')
 e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);p=load_compact(palette,e,m['archive_sha']);base=p.base
 q=x['transition_shadow_initial'];require(q['original_W_sha']==p.full_W_sha and q['base_sha']==p.transition_sha,'actual original initial native projector exact')
 pins={z['current_W']for z in x['transition_shadow_trained'].values()if z['status']=='complete'};require(len(pins)==1,'one actual observed trained W pin');expected=next(iter(pins))
 c0=torch.empty(0,dtype=torch.int64);v0=torch.empty(516,0)
 t=time.perf_counter();c,v,n,peak=sparse(base,c0,v0,x['lessons']);sp=time.perf_counter()-t
 require(full_digest(base,c,v)==expected,'actual current native trained W streaming exact')
 W=dense_base(base,c0,v0);t=time.perf_counter();a=replay(W,x['lessons']);dn=time.perf_counter()-t;require(t_sha(W)==expected and len(a)==n,'independent dense actual W exact')
 out=dict(status='complete',seed=x['seed'],source_sha=hashlib.sha256(raw).hexdigest(),initial_W=p.full_W_sha,trained_W=expected,scored_records=n,changed_columns=len(c),peak_columns=peak,sparse_s=sp,dense_s=dn,arms={})
 for key,arm in x.get('post_position_teaching',{}).get('arms',{}).items():
    shadow=arm.get('transition_shadow',{})
    if shadow.get('status')!='complete':out['arms'][key]=dict(status='no_actual_trained_W_pin');continue
    t=time.perf_counter();cc,vv,n1,pk=sparse(base,c,v,arm['lessons']);sp1=time.perf_counter()-t;require(full_digest(base,cc,vv)==shadow['current_W'],'actual independent post-teacher W streaming exact')
    trial=W.clone();t=time.perf_counter();z=replay(trial,arm['lessons']);dn1=time.perf_counter()-t;require(t_sha(trial)==shadow['current_W']and len(z)==n1,'actual independent dense post-teacher W exact')
    out['arms'][key]=dict(status='complete',scored_records=n1,changed_columns=len(cc),peak_columns=pk,sparse_s=sp1,dense_s=dn1,trained_W=shadow['current_W'])
 return out
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
